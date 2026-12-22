from typing import Any

import pytest
import torch
from ase import Atoms
from ase.build import molecule

from orb_models.common.atoms import graph_featurization as graph_feat
from orb_models.common.atoms.batch.graph_batch import AtomGraphs
from orb_models.common.models import fast_ops, gns
from orb_models.common.models.nn_util import mlp_and_layer_norm
from orb_models.common.models.rbf import ExpNormalSmearing
from orb_models.forcefield.forcefield_adapter import ForcefieldAtomsAdapter
from orb_models.forcefield.models.conservative_regressor import ConservativeForcefieldRegressor
from orb_models.forcefield.models.coulomb_module import CoulombModule
from orb_models.forcefield.models.forcefield_heads import EnergyHead, LatentChargeHead


def _sorted_edge_lengths_per_system(batch: AtomGraphs) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    offset = 0
    for count in batch.n_edge.tolist():
        lengths = batch.edge_features["vectors"][offset : offset + count].cpu().norm(dim=1)
        out.append(lengths.sort().values)
        offset += count
    return out


def test_batch_nonperiodic_radius_graph_matches_sequential() -> None:
    systems = [
        molecule("H2O"),
        Atoms("He", positions=[[0.0, 0.0, 0.0]], pbc=False),
        molecule("CH4"),
        molecule("C2H6"),
    ]
    for idx, atoms in enumerate(systems):
        atoms.positions = atoms.positions + idx * 0.25

    positions = torch.cat([torch.from_numpy(a.positions).float() for a in systems], dim=0)
    n_node = torch.tensor([len(a) for a in systems], dtype=torch.long)
    node_batch_index = torch.repeat_interleave(torch.arange(len(systems), dtype=torch.long), n_node)
    offsets = torch.zeros_like(n_node)
    offsets[1:] = n_node[:-1].cumsum(0)
    local_idx = torch.arange(positions.shape[0], dtype=torch.long) - offsets[node_batch_index]
    max_n_node = max(len(a) for a in systems)

    senders, receivers, edge_vectors, num_edges = graph_feat.batch_compute_nonperiodic_radius_graph(
        positions=positions,
        n_node=n_node,
        node_batch_index=node_batch_index,
        offsets=offsets,
        local_idx=local_idx,
        radius=4.5,
        max_n_node=max_n_node,
    )

    adapter = ForcefieldAtomsAdapter(radius=4.5, max_num_neighbors=20)
    seq_batch = AtomGraphs.batch([adapter.from_ase_atoms(a, device="cpu") for a in systems])

    assert torch.equal(num_edges.cpu(), seq_batch.n_edge.cpu())
    assert senders.shape == (int(num_edges.sum().item()),)
    assert receivers.shape == senders.shape

    offset = 0
    seq_lengths = _sorted_edge_lengths_per_system(seq_batch)
    for sys_idx, count in enumerate(num_edges.tolist()):
        fast_d = edge_vectors[offset : offset + count].norm(dim=1).sort().values
        torch.testing.assert_close(fast_d, seq_lengths[sys_idx], atol=1e-5, rtol=1e-5)
        offset += count


@pytest.mark.parametrize(
    "dev",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_adapter_omit_one_hot_and_precomputed_nonperiodic(dev: str) -> None:
    systems = [molecule("H2O"), molecule("NH3"), Atoms("Ar", positions=[[0.0, 0.0, 0.0]])]
    for idx, atoms in enumerate(systems):
        atoms.info["charge"] = float(idx - 1)
        atoms.info["spin"] = 1.0

    adapter = ForcefieldAtomsAdapter(radius=6.0, max_num_neighbors=20)
    batch_no_oh = adapter.from_ase_atoms_list(systems, device=dev, omit_one_hot=True)
    batch_with_oh = adapter.from_ase_atoms_list(systems, device=dev, omit_one_hot=False)

    assert "atomic_numbers_embedding" not in batch_no_oh.node_features
    assert "atomic_numbers_embedding" in batch_with_oh.node_features
    assert batch_no_oh._all_nonperiodic is True
    assert batch_no_oh._max_n_node == max(len(a) for a in systems)

    positions = batch_no_oh.positions.clone()
    atomic_numbers = batch_no_oh.atomic_numbers.clone()
    n_node = batch_no_oh.n_node.clone()
    node_batch_index = batch_no_oh.node_batch_index.clone()
    offsets = torch.zeros_like(n_node)
    offsets[1:] = n_node[:-1].cumsum(0)
    local_idx = (
        torch.arange(positions.shape[0], dtype=torch.long, device=positions.device)
        - offsets[node_batch_index]
    )
    max_n_node = max(len(a) for a in systems)

    senders, receivers, edge_vectors, num_edges = graph_feat.batch_compute_nonperiodic_radius_graph(
        positions=positions,
        n_node=n_node,
        node_batch_index=node_batch_index,
        offsets=offsets,
        local_idx=local_idx,
        radius=6.0,
        max_n_node=max_n_node,
    )
    precomp = adapter.from_precomputed_nonperiodic_gpu(
        positions=positions,
        atomic_numbers=atomic_numbers,
        n_node=n_node,
        node_batch_index=node_batch_index,
        local_idx=local_idx,
        senders=senders,
        receivers=receivers,
        n_edge=num_edges,
        total_atoms=int(n_node.sum().item()),
        max_n_node=max_n_node,
        edge_vectors=edge_vectors,
        total_charge=batch_no_oh.system_features["total_charge"],
        spin_multiplicity=batch_no_oh.system_features["spin_multiplicity"],
    )

    torch.testing.assert_close(precomp.positions, batch_no_oh.positions)
    torch.testing.assert_close(
        precomp.edge_features["vectors"], batch_no_oh.edge_features["vectors"]
    )
    torch.testing.assert_close(
        precomp.system_features["total_charge"],
        batch_no_oh.system_features["total_charge"],
    )


@pytest.mark.parametrize(
    "dev",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_direct_coulomb_padded_matches_edge_sum(dev: str) -> None:
    systems = [
        Atoms("Na", positions=[[0.0, 0.0, 0.0]]),
        molecule("H2O"),
        molecule("NH3"),
    ]
    adapter = ForcefieldAtomsAdapter(radius=6.0, max_num_neighbors=20)
    batch = adapter.from_ase_atoms_list(systems, device=dev)
    total_atoms = int(batch.n_node.sum().item())
    batch_idx = batch.node_batch_index
    n_node = batch.n_node
    n_systems = int(n_node.shape[0])

    torch.manual_seed(7)
    pos_pad = batch.positions.double().clone().requires_grad_(True)
    q_pad = torch.randn(total_atoms, dtype=torch.float64, device=pos_pad.device, requires_grad=True)

    pos_ref = pos_pad.detach().clone().requires_grad_(True)
    q_ref = q_pad.detach().clone().requires_grad_(True)

    coulomb = CoulombModule(direct_coulomb_erf_damping_sigma=1.0).to(pos_pad.device)
    e_pad = coulomb._direct_coulomb_padded(q_pad, pos_pad, batch_idx, n_node, n_systems)
    e_ref = coulomb._direct_coulomb(q_ref, pos_ref, batch_idx, n_node, n_systems)

    torch.testing.assert_close(e_pad, e_ref, atol=1e-10, rtol=1e-10)
    grad_pos_pad, grad_q_pad = torch.autograd.grad(e_pad.sum(), [pos_pad, q_pad])
    grad_pos_ref, grad_q_ref = torch.autograd.grad(e_ref.sum(), [pos_ref, q_ref])
    torch.testing.assert_close(grad_pos_pad, grad_pos_ref, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(grad_q_pad, grad_q_ref, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "dev",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_conservative_predict_omit_one_hot_and_stress_skip_parity(dev: str) -> None:
    torch.manual_seed(19)
    backbone = gns.MoleculeGNS(
        latent_dim=16,
        num_message_passing_steps=2,
        num_mlp_layers=1,
        mlp_hidden_dim=32,
        rbf_transform=ExpNormalSmearing(num_rbf=10),
        use_embedding=True,
        expects_atom_type_embedding=False,
    )
    heads: dict[str, Any] = {
        "energy": EnergyHead(
            latent_dim=16,
            num_mlp_layers=1,
            mlp_hidden_dim=32,
            predict_atom_avg=True,
            online_normalisation=True,
        ),
        "latent_charges": LatentChargeHead(latent_dim=16, num_mlp_layers=1, mlp_hidden_dim=32),
    }
    model = ConservativeForcefieldRegressor(
        heads=heads,
        model=backbone,
        coulomb_module=CoulombModule(direct_coulomb_erf_damping_sigma=1.0),
        pair_repulsion=True,
    ).to(dev)
    model.eval()
    with pytest.warns(UserWarning, match="experimental per-atom charges"):
        model.enable_charges()

    systems = [molecule("H2O"), molecule("CH4")]
    for idx, atoms in enumerate(systems):
        atoms.info["charge"] = float(idx)
        atoms.info["spin"] = 1.0

    adapter = ForcefieldAtomsAdapter(radius=6.0, max_num_neighbors=20)
    batch_full = adapter.from_ase_atoms_list(systems, device=dev, omit_one_hot=False)
    batch_lean = adapter.from_ase_atoms_list(systems, device=dev, omit_one_hot=True)

    model.enable_stress()
    out_with_stress = model.predict(batch_full)

    model.disable_stress()
    out_lean = model.predict(batch_lean)

    assert "stress" in out_with_stress
    assert "stress" not in out_lean
    torch.testing.assert_close(out_lean["energy"], out_with_stress["energy"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_lean["forces"], out_with_stress["forces"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out_lean["charges"], out_with_stress["charges"], atol=1e-5, rtol=1e-5
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and fast_ops.HAS_TRITON),
    reason="CUDA and Triton are required for FP16x2 kernel parity tests",
)
def test_fast_ops_fp16x2_and_mlp_fusion_cuda_parity() -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")

    x = torch.randn(512, 256, device=device, dtype=torch.float32)
    hi, lo = fast_ops.split_fp16x2(x)
    recon = hi.float() + lo.float() * fast_ops.FP16X2_INV_SCALE
    assert (recon - x).abs().max().item() < 5e-6

    node_mlp = (
        mlp_and_layer_norm(256, 256, 1024, 2, activation="silu", mlp_norm="rms_norm")
        .to(device)
        .eval()
    )
    for p in node_mlp.parameters():
        p.requires_grad_(False)
    x_fast = x.detach().clone().requires_grad_(True)

    y_fast = fast_ops.try_fused_mlp_and_norm(node_mlp, x_fast, training=False)
    assert y_fast is not None

    node_mlp_cpu = mlp_and_layer_norm(
        256, 256, 1024, 2, activation="silu", mlp_norm="rms_norm"
    ).eval()
    node_mlp_cpu.load_state_dict(node_mlp.state_dict())
    x_cpu = x.detach().cpu().requires_grad_(True)
    y_cpu = node_mlp_cpu(x_cpu)

    grad_out = torch.randn_like(y_fast)
    (dx_fast,) = torch.autograd.grad((y_fast * grad_out).sum(), x_fast)
    (dx_cpu,) = torch.autograd.grad((y_cpu * grad_out.cpu()).sum(), x_cpu)

    torch.testing.assert_close(y_fast.cpu(), y_cpu, atol=5e-5, rtol=5e-5)
    torch.testing.assert_close(dx_fast.cpu(), dx_cpu, atol=5e-5, rtol=5e-5)

    edge_mlp = (
        mlp_and_layer_norm(768, 256, 1024, 2, activation="silu", mlp_norm="rms_norm")
        .to(device)
        .eval()
    )
    for p in edge_mlp.parameters():
        p.requires_grad_(False)
    edges = torch.randn(640, 256, device=device, dtype=torch.float32, requires_grad=True)
    nodes = torch.randn(160, 256, device=device, dtype=torch.float32, requires_grad=True)
    senders = torch.randint(0, 160, (640,), device=device, dtype=torch.long)
    receivers = torch.randint(0, 160, (640,), device=device, dtype=torch.long)

    ye_fast = fast_ops.try_fused_edge_mlp(
        edge_mlp, edges, nodes, senders, receivers, training=False
    )
    assert ye_fast is not None

    edge_mlp_cpu = mlp_and_layer_norm(
        768, 256, 1024, 2, activation="silu", mlp_norm="rms_norm"
    ).eval()
    edge_mlp_cpu.load_state_dict(edge_mlp.state_dict())
    edges_cpu = edges.detach().cpu().requires_grad_(True)
    nodes_cpu = nodes.detach().cpu().requires_grad_(True)
    cat_cpu = torch.cat([edges_cpu, nodes_cpu[senders.cpu()], nodes_cpu[receivers.cpu()]], dim=-1)
    ye_cpu = edge_mlp_cpu(cat_cpu)

    ge = torch.randn_like(ye_fast)
    de_fast, dn_fast = torch.autograd.grad((ye_fast * ge).sum(), [edges, nodes])
    de_cpu, dn_cpu = torch.autograd.grad((ye_cpu * ge.cpu()).sum(), [edges_cpu, nodes_cpu])

    torch.testing.assert_close(ye_fast.cpu(), ye_cpu, atol=5e-5, rtol=5e-5)
    torch.testing.assert_close(de_fast.cpu(), de_cpu, atol=5e-5, rtol=5e-5)
    torch.testing.assert_close(dn_fast.cpu(), dn_cpu, atol=5e-5, rtol=5e-5)
