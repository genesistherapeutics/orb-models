"""Unit tests for condensed-phase periodic PME, Verlet neighbor-list skin, and CUDAGraph fast paths."""

from __future__ import annotations

from typing import Any, cast

import ase
import numpy as np
import pytest
import torch

from orb_models.common.models import gns
from orb_models.common.models.angular import SphericalHarmonics
from orb_models.common.models.nn_util import ChargeSpinConditioner
from orb_models.common.models.rbf import BesselBasis
from orb_models.forcefield.forcefield_adapter import ForcefieldAtomsAdapter
from orb_models.forcefield.inference._md_fast_state import (
    BatchedPeriodicMDFastState,
    PeriodicMDFastState,
)
from orb_models.forcefield.inference.calculator import ORBCalculator
from orb_models.forcefield.models.conservative_regressor import ConservativeForcefieldRegressor
from orb_models.forcefield.models.coulomb_module import CoulombModule
from orb_models.forcefield.models.forcefield_heads import (
    ChargeConditionedEnergyHead,
    LatentChargeHead,
)


def _make_small_orbmol_like_model(device: str = "cuda") -> ConservativeForcefieldRegressor:
    torch.manual_seed(0)
    latent_dim = 256
    backbone = gns.MoleculeGNS(
        latent_dim=latent_dim,
        num_message_passing_steps=2,
        num_mlp_layers=2,
        mlp_hidden_dim=512,
        rbf_transform=BesselBasis(r_max=6.0, num_bases=8),
        angular_transform=SphericalHarmonics(lmax=3, normalize=True, normalization="component"),
        outer_product_with_cutoff=True,
        use_embedding=True,
        interaction_params={"distance_cutoff": True, "attention_gate": "sigmoid"},
        conditioner=ChargeSpinConditioner(
            latent_dim=latent_dim, emits_node_embs=True, emits_edge_embs=False
        ),
        conditioning_type="additive",
        activation="silu",
        mlp_norm="rms_norm",
    )
    charge_head = LatentChargeHead(
        latent_dim=latent_dim, num_mlp_layers=2, mlp_hidden_dim=128, activation="silu"
    )
    energy_head = ChargeConditionedEnergyHead(
        latent_dim=latent_dim,
        num_mlp_layers=2,
        mlp_hidden_dim=128,
        predict_atom_avg=True,
        activation="silu",
        reference_energy=None,
    )
    model = ConservativeForcefieldRegressor(
        heads=cast(Any, {"energy": energy_head, "latent_charges": charge_head}),
        model=backbone,
        pair_repulsion=True,
        coulomb_module=CoulombModule(pme_accuracy=1e-6),
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.heads["energy"].reference.double()  # type: ignore[union-attr]
    return model


def _make_periodic_water_box(n_waters: int = 12, box_l: float = 11.5, seed: int = 7) -> ase.Atoms:
    rng = np.random.default_rng(seed)
    base = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    side = int(np.ceil(n_waters ** (1.0 / 3.0)))
    spacing = box_l / side
    coords = []
    idx = 0
    for ix in range(side):
        for iy in range(side):
            for iz in range(side):
                if idx >= n_waters:
                    break
                center = np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * spacing
                jitter = rng.normal(0.0, 0.05, size=(1, 3))
                coords.append(base + center + jitter)
                idx += 1
    pos = np.vstack(coords)
    numbers = np.tile([8, 1, 1], n_waters)
    atoms = ase.Atoms(numbers=numbers, positions=pos, cell=[box_l, box_l, box_l], pbc=True)
    atoms.info.update(charge=0, spin=1)
    return atoms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton PME fast path")
@pytest.mark.parametrize(
    ("is_batch", "total_charge", "shear"),
    [
        (False, 0.0, 0.0),
        (False, 1.0, 0.35),
        (True, 0.0, 0.25),
    ],
    ids=["single_neutral", "single_charged_triclinic", "batched_triclinic"],
)
def test_fast_shared_triton_pme_matches_fallback_pme(
    is_batch: bool, total_charge: float, shear: float
) -> None:
    """Shared-6A Triton B-spline PME matches fallback nvalchemiops PME on energy, forces, and dE/dq."""
    adapter = ForcefieldAtomsAdapter(radius=6.0, max_num_neighbors=120)
    a0 = _make_periodic_water_box(n_waters=10, box_l=12.2, seed=11)
    cell0 = a0.cell.array.copy()
    cell0[0, 1] = shear
    a0.set_cell(cell0, scale_atoms=True)
    a0.info["charge"] = total_charge

    if is_batch:
        a1 = _make_periodic_water_box(n_waters=8, box_l=11.4, seed=19)
        batch = adapter.from_ase_atoms_list([a0, a1], device="cuda")
    else:
        batch = adapter.from_ase_atoms(a0, device="cuda")

    n_atoms = batch.batch_total_n_node
    torch.manual_seed(123)
    pos_fast = batch.node_features["positions"].clone().detach().requires_grad_(True)
    q_fast = (torch.randn(n_atoms, 1, device="cuda") * 0.35).requires_grad_(True)
    batch.node_features["positions"] = pos_fast
    geom = batch.compute_differentiable_edge_vectors(
        use_stress_displacement=False, use_rotation=False
    )
    batch.edge_features["vectors"] = geom.edge_vectors
    batch.node_features["strained_positions"] = geom.strained_positions
    batch.system_features["strained_cell"] = geom.strained_cell

    coulomb = CoulombModule(pme_accuracy=1e-6).cuda().eval()
    e_fast, f_direct = coulomb.forward_with_forces(
        q_fast, batch, compute_forces=True, compute_stress=False, compute_rotational_grad=False
    )
    assert f_direct is not None, "Expected try_fast_shared_pbc_pme to trigger"
    grad_pos_q, dq_fast = torch.autograd.grad(e_fast.sum(), [pos_fast, q_fast], allow_unused=True)
    f_total_fast = f_direct if grad_pos_q is None else (-grad_pos_q + f_direct)

    # Force fallback path by clearing _gnn_edges_complete
    batch_ref = (
        adapter.from_ase_atoms_list([a0, a1], device="cuda")
        if is_batch
        else adapter.from_ase_atoms(a0, device="cuda")
    )
    batch_ref._gnn_edges_complete = False
    pos_ref = batch_ref.node_features["positions"].clone().detach().requires_grad_(True)
    q_ref = q_fast.detach().clone().requires_grad_(True)
    batch_ref.node_features["positions"] = pos_ref
    geom_ref = batch_ref.compute_differentiable_edge_vectors(
        use_stress_displacement=False, use_rotation=False
    )
    batch_ref.edge_features["vectors"] = geom_ref.edge_vectors
    batch_ref.node_features["strained_positions"] = geom_ref.strained_positions
    batch_ref.system_features["strained_cell"] = geom_ref.strained_cell

    e_ref, f_ref_direct = coulomb.forward_with_forces(
        q_ref, batch_ref, compute_forces=True, compute_stress=False, compute_rotational_grad=False
    )
    assert f_ref_direct is None
    grad_pos_ref, dq_ref = torch.autograd.grad(e_ref.sum(), [pos_ref, q_ref])
    f_total_ref = -grad_pos_ref

    torch.testing.assert_close(e_fast, e_ref, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(dq_fast, dq_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(f_total_fast, f_total_ref, atol=3e-3, rtol=3e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph fast path")
def test_periodic_md_fast_state_skin_and_cudagraph_parity() -> None:
    """PeriodicMDFastState Verlet skin + CUDAGraph replay matches eager full-rebuild evaluation."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        model = _make_small_orbmol_like_model(device="cuda")
        atoms = _make_periodic_water_box(n_waters=16, box_l=11.8, seed=21)

        st_cg = PeriodicMDFastState(
            model,
            atomic_numbers_np=atoms.numbers,
            radius=6.0,
            max_num_neighbors=120,
            device=torch.device("cuda"),
            verlet_skin=0.8,
            use_cudagraph=True,
        )
        st_ref = PeriodicMDFastState(
            model,
            atomic_numbers_np=atoms.numbers,
            radius=6.0,
            max_num_neighbors=120,
            device=torch.device("cuda"),
            verlet_skin=0.0,
            use_cudagraph=False,
        )

        rng = np.random.default_rng(5)
        pos = atoms.positions.copy()
        cell = atoms.cell.array.copy()
        for step in range(25):
            pos = pos + rng.normal(0.0, 0.03, size=pos.shape)
            if step == 12:
                scale = 1.004
                pos = pos * scale
                cell = cell * scale
            out_cg = st_cg.evaluate(pos, cell)
            out_ref = st_ref.evaluate(pos, cell)
            torch.testing.assert_close(out_cg["energy"], out_ref["energy"], atol=2.5e-2, rtol=2e-4)
            torch.testing.assert_close(out_cg["forces"], out_ref["forces"], atol=5e-3, rtol=5e-3)

        assert st_cg.skin_hits >= 18
        assert st_cg.cudagraph_captures >= 1
        assert st_cg.cudagraph_replays >= 20
    finally:
        torch.set_float32_matmul_precision(prev_prec)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for BatchedPeriodicMDFastState"
)
def test_batched_periodic_md_fast_state_matches_calculator() -> None:
    """BatchedPeriodicMDFastState matches per-box ORBCalculator across diffusive steps."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        model = _make_small_orbmol_like_model(device="cuda")
        adapter = ForcefieldAtomsAdapter(radius=6.0, max_num_neighbors=120)
        boxes = [
            _make_periodic_water_box(n_waters=10, box_l=11.2, seed=31),
            _make_periodic_water_box(n_waters=14, box_l=12.1, seed=32),
        ]
        batched = BatchedPeriodicMDFastState(
            model,
            atomic_numbers_list=[b.numbers for b in boxes],
            radius=6.0,
            max_num_neighbors=120,
            device="cuda",
            verlet_skin=0.8,
        )
        calc = ORBCalculator(model, atoms_adapter=adapter, device="cuda", verlet_skin=0.0)

        rng = np.random.default_rng(77)
        for _ in range(6):
            for b in boxes:
                b.positions = b.positions + rng.normal(0.0, 0.025, size=b.positions.shape)
            es, fs = batched.evaluate_all(
                [b.positions for b in boxes], [b.cell.array for b in boxes]
            )
            for i, b in enumerate(boxes):
                b.calc = calc
                calc.results = {}
                e_ref = float(b.get_potential_energy())
                f_ref = np.asarray(b.get_forces(), dtype=np.float64)
                assert es[i] == pytest.approx(e_ref, abs=2.5e-2, rel=2e-4)
                np.testing.assert_allclose(fs[i], f_ref, atol=5e-3, rtol=5e-3)
    finally:
        torch.set_float32_matmul_precision(prev_prec)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for TF32 shift regression test"
)
def test_periodic_boundary_bond_immune_to_tf32_cell_quantization() -> None:
    """Covalent pair straddling a non-dyadic box wall preserves exact FP32 bond length under TF32."""
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        # 24.13563 A rounds to 24.140625 A (+0.005 A error!) if computed via TF32 matmul!
        box_l = 24.13563
        d_bond = 0.9572
        atoms = ase.Atoms(
            "OH",
            positions=[[0.10, 5.0, 5.0], [box_l - (d_bond - 0.10), 5.0, 5.0]],
            cell=[box_l, box_l, box_l],
            pbc=True,
        )
        adapter = ForcefieldAtomsAdapter(radius=6.0, max_num_neighbors=120)
        batch = adapter.from_ase_atoms(atoms, device="cuda")
        geom = batch.compute_differentiable_edge_vectors(
            use_stress_displacement=False, use_rotation=False
        )
        lengths = geom.edge_vectors.norm(dim=1)
        min_len = float(lengths.min().item())
        assert abs(min_len - d_bond) < 5e-6, f"Expected {d_bond}, got {min_len}"
    finally:
        torch.set_float32_matmul_precision(prev_prec)
