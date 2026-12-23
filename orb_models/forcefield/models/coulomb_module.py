import inspect
import math
from typing import Any

import torch
from nvalchemiops.torch.interactions.electrostatics import (
    estimate_pme_parameters,
    particle_mesh_ewald,
)

from orb_models.common.atoms.batch.graph_batch import AtomGraphs
from orb_models.common.atoms.graph_featurization import _compute_neighbor_list_with_fallback
from orb_models.common.models.segment_ops import aggregate_nodes, segment_sum
from orb_models.forcefield.models._fast_pbc_pme import try_fast_shared_pbc_pme

COULOMB_CONSTANT = 14.3996  # eV*A/e^2
_PME_HAS_ENERGY_REDUCTION = "energy_reduction" in inspect.signature(particle_mesh_ewald).parameters


class CoulombModule(torch.nn.Module):
    """Computes long-range electrostatic energy from predicted charges.

    Returns per-system energy (E). Forces (−∂E/∂r) and stress (∂E/∂ε) are obtained by the caller via autograd.

    Non-periodic — erf-damped direct Coulomb sum:

        E = k/2 Σ_{i≠j} q_i q_j erf(r_ij / σ√2) / r_ij

    Periodic — Particle Mesh Ewald via nvalchemiops:

        E = E_real + E_reciprocal − E_self − E_background
        E_real        = 1/2 Σ_{i≠j} q_i q_j erfc(α r_ij / √2) / r_ij
        E_reciprocal  = FFT-based approximation
        E_self        = Σ_i (α / √(2π)) q_i²
        E_background  = (π / 2α²V) Q_total²

    where k = COULOMB_CONSTANT = 14.3996 eV·Å/e² (absorbed into scaled charges
    for the nvalchemiops call, which computes unitless q_i q_j / r).
    """

    coulomb_constant: torch.Tensor

    def __init__(
        self,
        direct_coulomb_erf_damping_sigma: float | None = None,
        pme_accuracy: float = 1e-6,
        pme_spline_order: int = 4,
    ):
        super().__init__()

        self.direct_coulomb_erf_damping_sigma = direct_coulomb_erf_damping_sigma
        self.pme_accuracy = pme_accuracy
        self.pme_spline_order = pme_spline_order

        self.register_buffer("coulomb_constant", torch.tensor(COULOMB_CONSTANT), persistent=True)

    def forward(
        self,
        latent_charges: torch.Tensor,
        batch: AtomGraphs,
        *,
        kwargs: dict[str, Any] = {},
    ) -> torch.Tensor:
        """Compute per-system electrostatic energy."""
        energy, _ = self.forward_with_forces(
            latent_charges,
            batch,
            compute_forces=False,
            compute_stress=True,
            kwargs=kwargs,
        )
        return energy

    def forward_with_forces(
        self,
        latent_charges: torch.Tensor,
        batch: AtomGraphs,
        *,
        compute_forces: bool = True,
        compute_stress: bool = False,
        compute_rotational_grad: bool = False,
        kwargs: dict[str, Any] = {},
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute per-system electrostatic energy and optional analytical PME forces."""
        # Validate kwargs against accepted PME parameters.
        _valid_pme_kwargs = {"pme_cutoff", "pme_alpha", "pme_mesh_dimensions"}
        if kwargs:
            unknown = set(kwargs) - _valid_pme_kwargs
            if unknown:
                raise ValueError(
                    f"Unknown kwargs: {unknown}, expected a subset of {sorted(_valid_pme_kwargs)}"
                )
        pme_kwargs = {k: v for k, v in kwargs.items() if k in _valid_pme_kwargs}

        positions = batch.node_features.get("strained_positions", batch.node_features["positions"])
        latent_charges = latent_charges.squeeze(-1).to(
            device=positions.device, dtype=positions.dtype
        )
        coul_const = self.coulomb_constant.to(device=positions.device, dtype=positions.dtype)
        batch_idx = batch.node_batch_index.to(device=positions.device)
        n_node = batch.n_node.to(device=positions.device)
        n_systems = n_node.shape[0]

        if getattr(batch, "_all_nonperiodic", None) is True and not pme_kwargs:
            return (
                self._direct_coulomb_padded(
                    latent_charges,
                    positions,
                    batch_idx,
                    n_node,
                    n_systems,
                    max_n_node=getattr(batch, "_max_n_node", None),
                ),
                None,
            )

        if (
            not self.training
            and not pme_kwargs
            and not compute_stress
            and not compute_rotational_grad
            and getattr(batch, "_all_periodic", None) is True
        ):
            scaled_charges = latent_charges * torch.sqrt(coul_const)
            fast_res = try_fast_shared_pbc_pme(
                scaled_charges,
                batch,
                spline_order=self.pme_spline_order,
                compute_forces=compute_forces,
                compute_stress=compute_stress,
            )
            if fast_res is not None:
                return fast_res

        cell = batch.system_features.get("strained_cell", batch.system_features["cell"])
        pbc = batch.system_features["pbc"]

        if getattr(batch, "_all_periodic", None) is True:
            return (
                self._particle_mesh_ewald(
                    latent_charges,
                    positions,
                    cell,
                    batch_idx,
                    pbc,
                    **pme_kwargs,
                ),
                None,
            )

        is_periodic = pbc.all(dim=-1)
        is_nonperiodic = (~pbc).all(dim=-1)
        if not (is_periodic | is_nonperiodic).all():
            raise NotImplementedError("1D and 2D PBC systems are not supported.")

        if not torch.compiler.is_compiling() and bool(is_nonperiodic.all().item()):
            return (
                self._direct_coulomb_padded(
                    latent_charges,
                    positions,
                    batch_idx,
                    n_node,
                    n_systems,
                    max_n_node=getattr(batch, "_max_n_node", None),
                ),
                None,
            )

        energy = torch.zeros(n_systems, device=positions.device, dtype=positions.dtype)

        # Non-periodic systems
        np_sys_idx = is_nonperiodic.nonzero(as_tuple=True)[0]
        if np_sys_idx.shape[0] > 0:
            np_atom_mask = is_nonperiodic[batch_idx]
            np_charges = latent_charges[np_atom_mask]
            np_positions = positions[np_atom_mask]
            np_n_node = n_node[np_sys_idx]
            np_batch_idx = torch.repeat_interleave(
                torch.arange(np_sys_idx.shape[0], device=batch_idx.device),
                np_n_node,
                output_size=np_positions.shape[0],
            )
            energy[np_sys_idx] = self._direct_coulomb_padded(
                np_charges, np_positions, np_batch_idx, np_n_node, np_sys_idx.shape[0]
            )

        # Periodic systems
        p_sys_idx = is_periodic.nonzero(as_tuple=True)[0]
        if p_sys_idx.shape[0] > 0:
            p_atom_mask = is_periodic[batch_idx]
            p_charges = latent_charges[p_atom_mask]
            p_positions = positions[p_atom_mask]
            p_cell = cell[p_sys_idx]
            p_n_node = n_node[p_sys_idx]
            p_pbc = batch.pbc[p_sys_idx]
            p_batch_idx = torch.repeat_interleave(
                torch.arange(p_sys_idx.shape[0], device=batch_idx.device), p_n_node
            )
            energy[p_sys_idx] = self._particle_mesh_ewald(
                p_charges,
                p_positions,
                p_cell,
                p_batch_idx,
                p_pbc,
                **pme_kwargs,
            )

        return energy, None

    def _direct_coulomb_padded(
        self,
        charges: torch.Tensor,
        positions: torch.Tensor,
        batch_idx: torch.Tensor,
        n_node: torch.Tensor,
        n_systems: int,
        max_n_node: int | None = None,
    ) -> torch.Tensor:
        """Fast sync-free padded direct Coulomb sum for molecular batches."""
        if n_systems == 0 or positions.shape[0] == 0:
            return positions.new_zeros((n_systems,))
        max_n = int(n_node.max().item()) if max_n_node is None else max_n_node
        if max_n == 0:
            return positions.new_zeros((n_systems,))
        if max_n > 256:
            return self._direct_coulomb(charges, positions, batch_idx, n_node, n_systems)

        pad_n = ((max_n + 15) // 16) * 16
        offsets = torch.zeros_like(n_node)
        offsets[1:] = n_node[:-1].cumsum(0)
        local_idx = torch.arange(positions.shape[0], device=positions.device) - offsets[batch_idx]

        pos_pad = positions.new_zeros((n_systems, pad_n, 3))
        q_pad = charges.new_zeros((n_systems, pad_n))
        pos_pad[batch_idx, local_idx] = positions
        q_pad[batch_idx, local_idx] = charges

        idx = torch.arange(pad_n, device=positions.device)
        valid = idx.unsqueeze(0) < n_node.unsqueeze(1)
        not_self = ~torch.eye(pad_n, dtype=torch.bool, device=positions.device).unsqueeze(0)
        valid_pair = valid.unsqueeze(2) & valid.unsqueeze(1) & not_self

        diff = pos_pad.unsqueeze(2) - pos_pad.unsqueeze(1)
        safe_dist_sq = (diff * diff).sum(dim=-1) + (~valid_pair).to(positions.dtype)
        safe_dist = torch.sqrt(safe_dist_sq)

        qq = (q_pad.unsqueeze(2) * q_pad.unsqueeze(1)) * valid_pair.to(positions.dtype)
        if self.direct_coulomb_erf_damping_sigma is None:
            pair_energy = qq / safe_dist
        else:
            convergence = torch.special.erf(
                safe_dist / (self.direct_coulomb_erf_damping_sigma * math.sqrt(2.0))
            )
            pair_energy = qq * convergence / safe_dist

        # Accumulate in float64 when in float32 to eliminate catastrophic cancellation
        if pair_energy.dtype == torch.float32:
            per_system = pair_energy.double().sum(dim=(1, 2)).to(positions.dtype)
        else:
            per_system = pair_energy.sum(dim=(1, 2))
        coul_const = self.coulomb_constant.to(device=positions.device, dtype=positions.dtype)
        return 0.5 * coul_const * per_system

    def _direct_coulomb(
        self,
        charges: torch.Tensor,
        positions: torch.Tensor,
        batch_idx: torch.Tensor,
        n_node: torch.Tensor,
        n_systems: int,
    ) -> torch.Tensor:
        """Vectorized direct Coulomb sum (fully connected, optionally erf-damped) for non-periodic systems.

        Scales as O(N²) in total atoms N (all N(N−1) pairs are computed and stored).
        """
        # Create fully connected senders and receivers (no self-loops)
        fc_senders, fc_receivers = _fully_connected_senders_receivers(n_node, positions.device)

        # Pairwise displacement vectors
        r_ij = positions[fc_senders] - positions[fc_receivers]
        dist = torch.norm(r_ij, dim=-1)

        if self.direct_coulomb_erf_damping_sigma is None:
            pair_energy = charges[fc_senders] * charges[fc_receivers] / dist
        else:
            convergence = torch.special.erf(
                dist / (self.direct_coulomb_erf_damping_sigma * math.sqrt(2.0))
            )
            pair_energy = charges[fc_senders] * charges[fc_receivers] * convergence / dist

        # Sum per-atom pair energies, then aggregate to per-system
        per_atom_energy = aggregate_nodes(
            pair_energy, (n_node - 1).repeat_interleave(n_node), reduction="sum"
        )
        per_system = segment_sum(per_atom_energy, batch_idx, n_systems)

        # Factor 0.5 for double counting, apply Coulomb constant
        coul_const = self.coulomb_constant.to(device=positions.device, dtype=positions.dtype)
        return 0.5 * coul_const * per_system

    def _particle_mesh_ewald(
        self,
        charges: torch.Tensor,
        positions: torch.Tensor,
        cell: torch.Tensor,
        batch_idx: torch.Tensor,
        pbc: torch.Tensor,
        *,
        pme_cutoff: float | None = None,
        pme_alpha: float | None = None,
        pme_mesh_dimensions: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Periodic PME energy.

        Scales as O(N log N) in total atoms N (real-space is O(N) due to
        erfc cutoff; reciprocal-space is O(N log N) due to FFT on the mesh).
        """
        cell_3d = cell.view(-1, 3, 3) if cell.dim() == 2 else cell
        is_single = cell_3d.shape[0] == 1
        pme_batch_idx = None if is_single else batch_idx.to(torch.int32)

        alpha, mesh_dimensions, neighbor_matrix, neighbor_shift_matrix = (
            _estimate_pme_params_and_neighbors(
                positions,
                cell,
                cell_3d,
                pbc,
                batch_idx=pme_batch_idx,
                accuracy=self.pme_accuracy,
                pme_cutoff=pme_cutoff,
                pme_alpha=pme_alpha,
                pme_mesh_dimensions=pme_mesh_dimensions,
            )
        )

        # nvalchemiops computes pure q_i*q_j/r (no Coulomb constant).
        # We absorb our constant by scaling charges: q_scaled = q * sqrt(k),
        # so E = k * sum(q_i*q_j/r) = sum(q_scaled_i * q_scaled_j / r).
        coul_const = self.coulomb_constant.to(device=positions.device, dtype=positions.dtype)
        scaled_charges = charges * torch.sqrt(coul_const)

        pme_call_kwargs: dict[str, Any] = {
            "positions": positions,
            "charges": scaled_charges,
            "cell": cell,
            "alpha": alpha,
            "mesh_dimensions": mesh_dimensions,
            "spline_order": self.pme_spline_order,
            "batch_idx": pme_batch_idx,
            "neighbor_matrix": neighbor_matrix.to(torch.int32),
            "neighbor_matrix_shifts": neighbor_shift_matrix.to(torch.int32),
            "mask_value": positions.shape[0],
            "accuracy": self.pme_accuracy,
        }
        if _PME_HAS_ENERGY_REDUCTION:
            pme_call_kwargs["energy_reduction"] = "system"
            per_system_energies = _particle_mesh_ewald(**pme_call_kwargs)
        else:
            pme_out = _particle_mesh_ewald(**pme_call_kwargs)
            atom_energies = pme_out[0] if isinstance(pme_out, tuple) else pme_out
            if is_single:
                per_system_energies = atom_energies.reshape(-1).sum().reshape(1)
            else:
                per_system_energies = segment_sum(
                    atom_energies.reshape(-1), batch_idx.long(), cell_3d.shape[0]
                )
        return per_system_energies.to(positions.dtype)


@torch.compiler.disable
def _particle_mesh_ewald(**kwargs):
    # Disable torch.compile due to graph breaks which slow down the operation.
    return particle_mesh_ewald(**kwargs)


@torch.compiler.disable
def _estimate_pme_params_and_neighbors(
    positions,
    cell,
    cell_3d,
    pbc,
    *,
    batch_idx,
    accuracy,
    pme_cutoff=None,
    pme_alpha=None,
    pme_mesh_dimensions=None,
):
    """Excluded from torch.compile — see "Additional notes" in https://github.com/NVIDIA/nvalchemi-toolkit-ops/pull/53."""
    n_total = positions.shape[0]
    with torch.no_grad():
        params = estimate_pme_parameters(positions, cell, batch_idx=batch_idx, accuracy=accuracy)
        # NOTE: Because we're using max cutoff over the batch, this will be batch-dependent,
        # which can cause batch non-determinism.
        cutoff = params.real_space_cutoff.max().item() if pme_cutoff is None else pme_cutoff
        alpha = params.alpha if pme_alpha is None else pme_alpha
        mesh_dimensions = (
            tuple(params.mesh_dimensions) if pme_mesh_dimensions is None else pme_mesh_dimensions
        )

        neighbor_matrix, num_neighbors, neighbor_shift_matrix = (
            _compute_neighbor_list_with_fallback(
                positions=positions,
                cell=cell_3d,
                pbc=pbc,
                cutoff=cutoff,
                batch_idx=batch_idx,
                fill_value=n_total,
            )
        )
    max_nn = max(int(num_neighbors.max().item()), 1)
    neighbor_matrix = neighbor_matrix[:, :max_nn]
    neighbor_shift_matrix = neighbor_shift_matrix[:, :max_nn, :]
    return alpha, mesh_dimensions, neighbor_matrix, neighbor_shift_matrix


def _fully_connected_senders_receivers(
    n_node: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create fully connected senders and receivers for a batch of non-periodic systems."""
    n_node_dev = n_node.to(device=device, dtype=torch.long)
    if n_node_dev.numel() == 0:
        empty = torch.empty(0, device=device, dtype=torch.long)
        return empty, empty
    max_n = int(n_node_dev.max().item())
    if max_n <= 1:
        empty = torch.empty(0, device=device, dtype=torch.long)
        return empty, empty

    offsets = torch.zeros(n_node_dev.shape[0], device=device, dtype=torch.long)
    offsets[1:] = n_node_dev[:-1].cumsum(0)

    idx = torch.arange(max_n, device=device, dtype=torch.long)
    valid = idx.unsqueeze(0) < n_node_dev.unsqueeze(1)
    not_self = ~torch.eye(max_n, dtype=torch.bool, device=device).unsqueeze(0)
    mask = valid.unsqueeze(2) & valid.unsqueeze(1) & not_self

    b_idx, s_loc, r_loc = mask.nonzero(as_tuple=True)
    base = offsets[b_idx]
    return base + s_loc, base + r_loc
