from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, cast, override

import ase
import numpy as np
import torch

if TYPE_CHECKING:
    import torch_sim as ts

try:
    import torch_sim as ts

    _TORCH_SIM_AVAILABLE = True
except ImportError:
    ts = None  # type: ignore[assignment]
    _TORCH_SIM_AVAILABLE = False

from orb_models.common.atoms import featurization as feat_utils
from orb_models.common.atoms import graph_featurization as graph_feat
from orb_models.common.atoms.abstract_atoms_adapter import AbstractAtomsAdapter
from orb_models.common.atoms.batch.graph_batch import AtomGraphs
from orb_models.common.torch_utils import get_device


class ForcefieldAtomsAdapter(AbstractAtomsAdapter):
    """Adapter for converting external-library atomic representations to AtomGraphs for a forcefield model."""

    output_cls = AtomGraphs
    _deprecated_args = set()

    def __init__(
        self,
        radius: float,
        max_num_neighbors: int,
        min_num_neighbors: int | None = None,
        max_num_neighbors_alpha: float | None = None,
        extra_features: dict | None = None,
        **kwargs,
    ) -> None:
        """Initialize the ForcefieldAtomsAdapter.

        Args:
            radius: radius for edge construction.
            max_num_neighbors: maximum number of neighbours each node can send messages to.
                NOTE: if max_num_neighbors_alpha is set, then during training, this
                maximum will defines the upper limit of a distribution over number of neighbours.
            min_num_neighbors: min number of neighbours each node can send messages to.
                NOTE: if min_num_neighbors_alpha is set, then during training, this
                minimum will defines the upper limit of a distribution over number of neighbours.
                If not, min_num_neighbors would not be used.
            max_num_neighbors_alpha: parameter controlling how heavily-weighted our
                distribtution over number of neighbours is towards the maximum.
                - alpha = None means no distribution, always max_num_neighbors
                - alpha = 0 means uniform distribution
                - alpha = inf means all probability on the maximum
                - If neighbours are in the range [3, 20], then:
                    - alpha=1 places 5x more probability on 20 than 3
                    - alpha=2 places 30x more probability on 20 than 3
            extra_features: Dictionary specifying which extra features to use.
                Format: {'node': [...], 'edge': [...], 'graph': [...]}
        """
        super().__init__(
            radius=radius,
            max_num_neighbors=max_num_neighbors,
            extra_features=extra_features,
            **kwargs,
        )
        self.min_num_neighbors = min_num_neighbors
        self.max_num_neighbors_alpha = max_num_neighbors_alpha

    @override
    def from_ase_atoms(
        self,
        atoms: ase.Atoms,
        *,
        max_num_neighbors: int | None = None,
        edge_method: graph_feat.EdgeCreationMethod | None = None,
        half_supercell: bool | None = None,
        wrap: bool = True,
        device: torch.device | str | None = None,
        output_dtype: torch.dtype | None = None,
        graph_construction_dtype: torch.dtype | None = None,
        system_id: int | None = None,
        omit_one_hot: bool = False,
    ) -> AtomGraphs:
        """Convert an ase.Atoms object into our internal AtomGraphs format, ready for use in a model.

        Args:
            atoms: ase.Atoms object
            max_num_neighbors: Maximum number of neighbors each node can send messages to.
                If None, will use self.max_num_neighbors.
            edge_method (EdgeCreationMethod, optional): The method to use for graph edge construction. If None, defaults to knn_alchemi.
            half_supercell (bool): Whether to use half the supercell for graph construction, and then symmetrize.
                This flag does not affect the resulting graph; it is purely an optimization that can double
                throughput and half memory for very large cells (e.g. 5k+ atoms). For smaller systems, it can harm
                performance due to additional computation to enforce max_num_neighbors.
            wrap: whether to wrap atomic positions into the central unit cell (if there is one).
            device: The device to put the tensors on.
            output_dtype: The dtype to use for all floating point tensors stored on the AtomGraphs object.
            graph_construction_dtype: The dtype to use for floating point tensors in the graph construction.
            system_id: Optional index that is relative to a particular dataset.
        """
        output_dtype = torch.get_default_dtype() if output_dtype is None else output_dtype
        graph_construction_dtype = (
            torch.get_default_dtype()
            if graph_construction_dtype is None
            else graph_construction_dtype
        )
        self._validate_inputs(atoms, output_dtype)

        resolved_device = get_device(device)
        out_device = torch.device("cpu") if device is None else resolved_device
        max_num_neighbors = max_num_neighbors or self.max_num_neighbors
        assert self.radius is not None, "radius must be set"
        assert max_num_neighbors is not None, "max_num_neighbors must be set"

        info = atoms.info
        is_simple_single = (
            system_id is None
            and not atoms.constraints
            and "node_features" not in info
            and "edge_features" not in info
            and "graph_features" not in info
            and "node_targets" not in info
            and "edge_targets" not in info
            and "graph_targets" not in info
        )
        if is_simple_single and edge_method in (None, "knn_alchemi"):
            n_atoms = len(atoms)
            np_float = np.float64 if output_dtype == torch.float64 else np.float32
            pos_f64 = np.asarray(atoms.positions, dtype=np.float64)
            cell_f64 = np.asarray(atoms.cell.array, dtype=np.float64)
            pbc_bool = tuple(bool(x) for x in atoms._pbc)
            all_pbc = all(pbc_bool)
            no_pbc = not any(pbc_bool)

            if wrap and all_pbc and np.any(cell_f64 != 0.0):
                # Wrap in float64 before float32 cast so large unwrapped MD coordinates
                # retain sub-femtometer precision (matches map_to_pbc_cell).
                frac = np.linalg.solve(cell_f64.T, pos_f64.T).T % 1.0
                frac[np.isclose(frac, 1.0, rtol=1e-12, atol=1e-12)] = 0.0
                pos_f64 = frac @ cell_f64

            pos_np = pos_f64.astype(np_float, copy=False)
            cell_np = cell_f64.astype(np_float, copy=False)
            positions = torch.from_numpy(pos_np).to(device=resolved_device, dtype=output_dtype)
            cell = torch.from_numpy(cell_np).to(device=resolved_device, dtype=output_dtype)
            pbc = torch.tensor(pbc_bool, dtype=torch.bool, device=resolved_device)

            if wrap and any(pbc_bool) and not all_pbc:
                positions = feat_utils.map_to_pbc_cell(positions, cell, pbc)

            pos_graph = (
                positions
                if graph_construction_dtype == output_dtype
                else positions.to(dtype=graph_construction_dtype)
            )
            cell_graph = (
                cell
                if graph_construction_dtype == output_dtype
                else cell.to(dtype=graph_construction_dtype)
            )
            edge_index, edge_vectors, unit_shifts, neighbor_ptr, edges_complete = (
                graph_feat.compute_pbc_radius_graph(  # type: ignore[misc]
                    positions=pos_graph,
                    cell=cell_graph,
                    pbc=pbc,
                    radius=self.radius,
                    max_number_neighbors=max_num_neighbors,
                    edge_method=edge_method,
                    half_supercell=half_supercell,
                    float_dtype=graph_construction_dtype,
                    device=resolved_device,
                    return_csr_info=True,
                )
            )
            if edge_vectors.dtype != output_dtype:
                edge_vectors = edge_vectors.to(dtype=output_dtype)
            if unit_shifts.dtype != output_dtype:
                unit_shifts = unit_shifts.to(dtype=output_dtype)

            senders, receivers = edge_index[0], edge_index[1]
            atomic_numbers = torch.from_numpy(np.asarray(atoms.numbers, dtype=np.int64)).to(
                device=resolved_device
            )
            node_feats: dict[str, torch.Tensor] = {
                "positions": positions,
                "atomic_numbers": atomic_numbers,
                "atom_identity": torch.arange(n_atoms, dtype=torch.long, device=resolved_device),
            }
            if not omit_one_hot:
                node_feats["atomic_numbers_embedding"] = torch.nn.functional.one_hot(
                    atomic_numbers, num_classes=118
                ).to(dtype=output_dtype)

            edge_feats = {
                "vectors": edge_vectors,
                "unit_shifts": unit_shifts,
            }
            cell_3d = cell.unsqueeze(0)
            graph_feats: dict[str, torch.Tensor] = {
                "cell": cell_3d,
                "pbc": pbc.unsqueeze(0),
            }
            if "charge" in info or "spin" in info:
                assert "charge" in info and "spin" in info, (
                    "Charge and spin must be present together"
                )
                chg, spin = info["charge"], info["spin"]
                assert isinstance(chg, float | int), "Charge must be a float or int"
                assert isinstance(spin, float | int), "Spin must be a float or int"
                cs_t = torch.tensor([chg, spin], dtype=output_dtype, device=resolved_device)
                graph_feats["total_charge"] = cs_t[0:1]
                graph_feats["spin_multiplicity"] = cs_t[1:2]

            raw_tags = atoms.arrays.get("tags")
            if raw_tags is not None:
                tags = torch.from_numpy(np.asarray(raw_tags)).to(
                    device=resolved_device, dtype=output_dtype
                )
            else:
                tags = positions.new_zeros((n_atoms,))

            n_node = torch.tensor([n_atoms], dtype=torch.long, device=resolved_device)
            n_edge = torch.tensor([senders.shape[0]], dtype=torch.long, device=resolved_device)
            node_batch_index = torch.zeros(n_atoms, dtype=torch.int64, device=resolved_device)
            max_num_neighbors_t = torch.tensor(
                [max_num_neighbors], dtype=torch.long, device=resolved_device
            )
            out_graph = AtomGraphs(
                senders=senders,
                receivers=receivers,
                n_node=n_node,
                n_edge=n_edge,
                node_features=node_feats,
                edge_features=edge_feats,
                system_features=graph_feats,
                node_targets={},
                edge_targets={},
                system_targets={},
                fix_atoms=None,
                tags=tags,
                radius=self.radius,
                max_num_neighbors=max_num_neighbors_t,
                system_id=None,
                _batch_total_n_node=n_atoms,
                _node_batch_index=node_batch_index,
                _all_nonperiodic=(True if no_pbc else None),
                _all_periodic=(True if all_pbc else None),
                _gnn_edges_complete=edges_complete,
                _neighbor_ptr=neighbor_ptr,
                _max_n_node=n_atoms,
            )
            if output_dtype == torch.float32:
                out_graph._cell_bytes = cell_np.tobytes()
                out_graph._cell_bytes_ver = (id(cell_3d), cell_3d._version)
            if out_device != resolved_device:
                return out_graph.to(device=out_device)
            return out_graph

        positions = torch.from_numpy(atoms.positions)
        cell = torch.from_numpy(atoms.cell.array)
        pbc = torch.from_numpy(atoms.pbc)
        if wrap:
            positions = feat_utils.map_to_pbc_cell(positions, cell, pbc)

        edge_index, edge_vectors, unit_shifts, neighbor_ptr, edges_complete = (
            graph_feat.compute_pbc_radius_graph(  # type: ignore[misc]
                positions=positions,
                cell=cell,
                pbc=pbc,
                radius=self.radius,
                max_number_neighbors=max_num_neighbors,
                edge_method=edge_method,
                half_supercell=half_supercell,
                float_dtype=graph_construction_dtype,
                device=device,
                return_csr_info=True,
            )
        )
        senders, receivers = edge_index[0], edge_index[1]

        node_feats = {
            **atoms.info.get("node_features", {}),
            "positions": positions,
            "atomic_numbers": torch.from_numpy(atoms.numbers).to(torch.long),
            "atomic_numbers_embedding": feat_utils.get_atom_embedding(atoms),
            "atom_identity": torch.arange(len(atoms)).to(torch.long),
        }
        edge_feats = {
            **atoms.info.get("edge_features", {}),
            "vectors": edge_vectors,
            "unit_shifts": unit_shifts,
        }
        graph_feats = {
            **atoms.info.get("graph_features", {}),
            "cell": cell,
            "pbc": pbc,
            **_get_charge_and_spin(atoms),
        }

        # Add a batch dimension to non-scalar graph features/targets
        graph_feats = {k: v.unsqueeze(0) if v.numel() > 1 else v for k, v in graph_feats.items()}
        graph_targets = {
            k: v.unsqueeze(0) if v.numel() > 1 else v
            for k, v in atoms.info.get("graph_targets", {}).items()
        }

        return AtomGraphs(
            senders=senders,
            receivers=receivers,
            n_node=torch.tensor([len(positions)]),
            n_edge=torch.tensor([len(senders)]),
            node_features=node_feats,
            edge_features=edge_feats,
            system_features=graph_feats,
            node_targets=deepcopy(atoms.info.get("node_targets", {})),
            edge_targets=deepcopy(atoms.info.get("edge_targets", {})),
            system_targets=deepcopy(graph_targets),
            fix_atoms=feat_utils.ase_fix_atoms_to_tensor(atoms),
            tags=feat_utils.get_ase_tags(atoms),
            radius=self.radius,
            max_num_neighbors=torch.tensor([max_num_neighbors]),
            system_id=(torch.LongTensor([system_id]) if system_id is not None else system_id),
            _all_periodic=(True if bool(pbc.all().item()) else None),
            _gnn_edges_complete=edges_complete,
            _neighbor_ptr=neighbor_ptr,
        ).to(device=device, dtype=output_dtype)

    @override
    def from_ase_atoms_list(
        self,
        atoms: list[ase.Atoms],
        *,
        max_num_neighbors: int | None = None,
        edge_method: graph_feat.EdgeCreationMethod | None = None,
        wrap: bool = True,
        device: torch.device | str | None = None,
        output_dtype: torch.dtype | None = None,
        graph_construction_dtype: torch.dtype | None = None,
        omit_one_hot: bool = False,
    ) -> AtomGraphs:
        """Convert a list of ase.Atoms into a single batched AtomGraphs using parallel graph construction.

        This method leverages the batched Alchemi-based graph construction for better performance
        compared to processing atoms one by one.

        Args:
            atoms: List of ase.Atoms objects.
            max_num_neighbors: Maximum number of neighbors each node can send messages to.
                If None, will use self.max_num_neighbors.
            edge_method: The method to use for graph edge construction. If None, defaults to knn_alchemi.
            wrap: Whether to wrap atomic positions into the central unit cell.
            device: The device to put the tensors on.
            output_dtype: The dtype to use for all floating point tensors on the AtomGraphs.
            graph_construction_dtype: The dtype to use for floating point tensors in graph construction.
            omit_one_hot: Skip constructing the [N, 118] one-hot embedding when not used by the model.
        """
        if len(atoms) == 0:
            raise ValueError("atoms list must not be empty")

        # Fall back to sequential processing for single atom
        if len(atoms) == 1:
            return self.from_ase_atoms(
                atoms[0],
                max_num_neighbors=max_num_neighbors,
                edge_method=edge_method,
                wrap=wrap,
                device=device,
                output_dtype=output_dtype,
                graph_construction_dtype=graph_construction_dtype,
                omit_one_hot=omit_one_hot,
            )

        output_dtype = torch.get_default_dtype() if output_dtype is None else output_dtype
        graph_construction_dtype = (
            torch.get_default_dtype()
            if graph_construction_dtype is None
            else graph_construction_dtype
        )

        # Resolve device early so all tensors are on the same device
        resolved_device = get_device(device)

        max_neighbors_eff = max_num_neighbors or self.max_num_neighbors
        assert max_neighbors_eff is not None, "max_num_neighbors must be set"
        assert self.radius is not None, "radius must be set"

        # Fast path check for standard non-periodic molecular batches
        can_use_fast_nonpbc = edge_method in (None, "knn_alchemi") and max_neighbors_eff != -1
        max_n_node = 0
        total_atoms = 0
        has_any_charge_spin = False
        has_all_charge_spin = True
        has_any_tags = False

        for a in atoms:
            self._validate_inputs(a, output_dtype)
            n_i = len(a)
            total_atoms += n_i
            if n_i > max_n_node:
                max_n_node = n_i
            if can_use_fast_nonpbc:
                info = a.info
                if (
                    a._pbc.any()
                    or a.constraints
                    or "node_features" in info
                    or "edge_features" in info
                    or "graph_features" in info
                    or "node_targets" in info
                    or "edge_targets" in info
                    or "graph_targets" in info
                ):
                    can_use_fast_nonpbc = False
                has_cs = "charge" in info or "spin" in info
                if has_cs:
                    assert "charge" in info and "spin" in info, (
                        "Charge and spin must be present together"
                    )
                    assert isinstance(info["charge"], float | int), "Charge must be a float or int"
                    assert isinstance(info["spin"], float | int), "Spin must be a float or int"
                    has_any_charge_spin = True
                else:
                    has_all_charge_spin = False
                if a.arrays.get("tags") is not None:
                    has_any_tags = True

        if can_use_fast_nonpbc and max_n_node <= max_neighbors_eff + 1 and total_atoms > 0:
            if has_any_charge_spin and not has_all_charge_spin:
                raise ValueError("Either all atoms must have charge and spin, or none of them.")

            n_systems = len(atoms)
            np_float = np.float64 if output_dtype == torch.float64 else np.float32
            pos_np = np.concatenate([a.positions for a in atoms], axis=0).astype(
                np_float, copy=False
            )
            num_np = np.concatenate([a.numbers for a in atoms], axis=0).astype(np.int64, copy=False)
            n_atoms_np = np.fromiter((len(a) for a in atoms), dtype=np.int64, count=n_systems)

            offsets_np = np.zeros(n_systems, dtype=np.int64)
            offsets_np[1:] = np.cumsum(n_atoms_np[:-1])
            batch_idx_np = np.repeat(np.arange(n_systems, dtype=np.int64), n_atoms_np)
            local_idx_np = np.arange(total_atoms, dtype=np.int64) - offsets_np[batch_idx_np]

            positions = torch.from_numpy(pos_np).to(device=resolved_device, dtype=output_dtype)
            atomic_numbers = torch.from_numpy(num_np).to(device=resolved_device)
            n_node = torch.from_numpy(n_atoms_np).to(device=resolved_device)
            offsets = torch.from_numpy(offsets_np).to(device=resolved_device)
            node_batch_index = torch.from_numpy(batch_idx_np).to(device=resolved_device)
            local_idx = torch.from_numpy(local_idx_np).to(device=resolved_device)

            pos_graph = (
                positions
                if graph_construction_dtype == output_dtype
                else positions.to(dtype=graph_construction_dtype)
            )
            senders, receivers, edge_vectors, batch_num_edges = (
                graph_feat.batch_compute_nonperiodic_radius_graph(
                    positions=pos_graph,
                    n_node=n_node,
                    node_batch_index=node_batch_index,
                    offsets=offsets,
                    local_idx=local_idx,
                    radius=float(self.radius),
                    max_n_node=max_n_node,
                )
            )
            if edge_vectors.dtype != output_dtype:
                edge_vectors = edge_vectors.to(dtype=output_dtype)

            node_feats: dict[str, torch.Tensor] = {
                "positions": positions,
                "atomic_numbers": atomic_numbers,
                "atom_identity": local_idx,
            }
            if not omit_one_hot:
                node_feats["atomic_numbers_embedding"] = torch.nn.functional.one_hot(
                    atomic_numbers, num_classes=118
                ).to(dtype=output_dtype)

            edge_feats = {
                "vectors": edge_vectors,
                "unit_shifts": positions.new_zeros((senders.shape[0], 3)),
            }
            graph_feats: dict[str, torch.Tensor] = {
                "cell": positions.new_zeros((n_systems, 3, 3)),
                "pbc": torch.zeros((n_systems, 3), dtype=torch.bool, device=resolved_device),
            }
            if has_any_charge_spin:
                cs_np = np.array(
                    [[a.info["charge"], a.info["spin"]] for a in atoms], dtype=np_float
                )
                cs_t = torch.from_numpy(cs_np).to(device=resolved_device, dtype=output_dtype)
                graph_feats["total_charge"] = cs_t[:, 0].contiguous()
                graph_feats["spin_multiplicity"] = cs_t[:, 1].contiguous()

            if has_any_tags:
                tags = torch.cat([feat_utils.get_ase_tags(a) for a in atoms], dim=0).to(
                    device=resolved_device, dtype=output_dtype
                )
            else:
                tags = positions.new_zeros((total_atoms,))

            max_num_neighbors_tensor = torch.full_like(n_node, fill_value=max_neighbors_eff)
            return AtomGraphs(
                senders=senders,
                receivers=receivers,
                n_node=n_node,
                n_edge=batch_num_edges,
                node_features=node_feats,
                edge_features=edge_feats,
                system_features=graph_feats,
                node_targets={},
                edge_targets={},
                system_targets={},
                system_id=None,
                fix_atoms=None,
                tags=tags,
                radius=self.radius,
                max_num_neighbors=max_num_neighbors_tensor,
                _batch_total_n_node=total_atoms,
                _node_batch_index=node_batch_index,
                _all_nonperiodic=True,
                _max_n_node=max_n_node,
            )

        # Extract per-system data
        all_positions = []
        all_cells = []
        all_pbcs = []
        all_atomic_numbers = []
        all_atomic_numbers_embedding = []
        all_fix_atoms = []
        all_tags = []
        n_atoms = []

        for a in atoms:
            positions_i = torch.from_numpy(a.positions)
            cell_i = torch.from_numpy(a.cell.array)
            pbc_i = torch.from_numpy(a.pbc)

            all_positions.append(positions_i)
            all_cells.append(cell_i)
            all_pbcs.append(pbc_i)
            all_atomic_numbers.append(torch.from_numpy(a.numbers).to(torch.long))
            all_atomic_numbers_embedding.append(feat_utils.get_atom_embedding(a))
            all_fix_atoms.append(feat_utils.ase_fix_atoms_to_tensor(a))
            all_tags.append(feat_utils.get_ase_tags(a))
            n_atoms.append(len(a))

        # Build batched tensors and move to resolved device
        positions = torch.cat(all_positions, dim=0).to(device=resolved_device)
        cells = torch.stack(all_cells, dim=0).to(device=resolved_device)
        pbcs = torch.stack(all_pbcs, dim=0).to(device=resolved_device)
        n_node = torch.tensor(n_atoms, dtype=torch.long, device=resolved_device)
        node_batch_index = torch.arange(
            len(atoms), dtype=torch.int64, device=resolved_device
        ).repeat_interleave(n_node)

        if wrap:
            positions = feat_utils.batch_map_to_pbc_cell(
                positions=positions, cell=cells, pbc=pbcs, n_node=n_node
            )

        max_num_neighbors = max_num_neighbors or self.max_num_neighbors
        assert max_num_neighbors is not None, "max_num_neighbors must be set"
        assert self.radius is not None, "radius must be set"
        max_num_neighbors_tensor = torch.full_like(n_node, fill_value=max_num_neighbors)
        (
            edge_index,
            edge_vectors,
            unit_shifts,
            batch_num_edges,
            neighbor_ptr,
            edges_complete,
        ) = graph_feat.batch_compute_pbc_radius_graph(
            positions=positions.contiguous(),
            cells=cells,
            pbcs=pbcs,
            radius=torch.tensor([self.radius], device=resolved_device),
            max_number_neighbors=max_num_neighbors_tensor,
            n_node=n_node,
            node_batch_index=node_batch_index,
            edge_method=edge_method,
            device=resolved_device,
            return_csr_info=True,
        )
        senders = edge_index[0].long()
        receivers = edge_index[1].long()

        atomic_numbers = torch.cat(all_atomic_numbers, dim=0)
        node_feats = {
            "positions": positions,
            "atomic_numbers": atomic_numbers,
            "atom_identity": torch.cat([torch.arange(n, dtype=torch.long) for n in n_atoms], dim=0),
        }
        if not omit_one_hot:
            node_feats["atomic_numbers_embedding"] = torch.cat(all_atomic_numbers_embedding, dim=0)

        # Concatenate fix_atoms: None if no system has constraints
        if any(f is not None for f in all_fix_atoms):
            fix_atoms = torch.cat(
                [
                    f if f is not None else torch.zeros(n, dtype=torch.bool)
                    for f, n in zip(all_fix_atoms, n_atoms, strict=True)
                ],
                dim=0,
            )
        else:
            fix_atoms = None

        tags = torch.cat(all_tags, dim=0)

        edge_feats = {
            "vectors": edge_vectors,
            "unit_shifts": unit_shifts.to(dtype=output_dtype),
        }
        graph_feats = {
            "cell": cells,
            "pbc": pbcs,
        }

        # Merge extra features from atoms.info
        node_feats.update(_batch_info_tensors(atoms, "node_features"))
        edge_feats.update(_batch_info_tensors(atoms, "edge_features"))
        graph_feats.update(_batch_info_tensors(atoms, "graph_features", system_level=True))

        # Collect targets from atoms.info
        node_targets = _batch_info_tensors(atoms, "node_targets")
        edge_targets = _batch_info_tensors(atoms, "edge_targets")
        system_targets = _batch_info_tensors(atoms, "graph_targets", system_level=True)

        # Collect charge and spin: all-or-nothing semantics
        charge_spin_list = [_get_charge_and_spin(a) for a in atoms]
        has_charge_spin = [bool(cs) for cs in charge_spin_list]
        if any(has_charge_spin):
            if not all(has_charge_spin):
                raise ValueError("Either all atoms must have charge and spin, or none of them.")
            graph_feats["total_charge"] = torch.cat(
                [cs["total_charge"] for cs in charge_spin_list], dim=0
            )
            graph_feats["spin_multiplicity"] = torch.cat(
                [cs["spin_multiplicity"] for cs in charge_spin_list], dim=0
            )

        return AtomGraphs(
            senders=senders,
            receivers=receivers,
            n_node=n_node,
            n_edge=batch_num_edges,
            node_features=node_feats,
            edge_features=edge_feats,
            system_features=graph_feats,
            node_targets=node_targets,
            edge_targets=edge_targets,
            system_targets=system_targets,
            system_id=None,
            fix_atoms=fix_atoms,
            tags=tags,
            radius=self.radius,
            max_num_neighbors=max_num_neighbors_tensor,
            _batch_total_n_node=sum(n_atoms),
            _node_batch_index=node_batch_index,
            _all_periodic=(True if bool(pbcs.all().item()) else None),
            _gnn_edges_complete=edges_complete,
            _neighbor_ptr=neighbor_ptr,
        ).to(device=resolved_device, dtype=output_dtype)

    def from_torchsim_state(
        self,
        state: ts.SimState,
        *,
        max_num_neighbors: int | None = None,
        edge_method: graph_feat.EdgeCreationMethod | None = None,
        wrap: bool = True,
        device: torch.device | str | None = None,
        output_dtype: torch.dtype | None = None,
        graph_construction_dtype: torch.dtype | None = None,
    ) -> AtomGraphs:
        """Convert a SimState object into AtomGraphs format, ready for use in an ORB model.

        Requires torch_sim to be installed. Install with: pip install torch-sim-atomistic

        Args:
            state: SimState object containing atomic positions, cell, and atomic numbers.
            max_num_neighbors: Maximum number of neighbors each node can send messages to.
                If None, will use self.max_num_neighbors.
            edge_method (EdgeCreationMethod, optional): The method to use for graph edge
                construction. If None, the edge method is chosen automatically.
            wrap: Whether to wrap atomic positions into the central unit cell.
            device: The device to put the tensors on.
            output_dtype: The dtype to use for all floating point tensors on the AtomGraphs.
            graph_construction_dtype: The dtype to use for floating point tensors in the
                graph construction.
        """
        if not _TORCH_SIM_AVAILABLE:
            raise ImportError(
                "torch_sim is required for from_torchsim_state(). "
                "Install it with: pip install orb-models[torchsim]"
            )
        output_dtype = torch.get_default_dtype() if output_dtype is None else output_dtype
        graph_construction_dtype = (
            torch.get_default_dtype()
            if graph_construction_dtype is None
            else graph_construction_dtype
        )

        n_node = state.n_atoms_per_system
        if state.system_idx is not None:
            node_batch_index = state.system_idx.contiguous()
        else:
            node_batch_index = torch.arange(
                n_node.shape[0], dtype=torch.int64, device=device
            ).repeat_interleave(n_node)

        positions = state.positions
        cell = state.row_vector_cell.contiguous()
        pbc = torch.repeat_interleave(
            cast(torch.Tensor, state.pbc).view(-1, 3), n_node.shape[0], dim=0
        )
        if wrap:
            positions = feat_utils.batch_map_to_pbc_cell(
                positions=positions, cell=cell, pbc=pbc, n_node=n_node
            )

        max_num_neighbors = max_num_neighbors or self.max_num_neighbors
        assert self.radius is not None, "radius must be set"
        assert max_num_neighbors is not None, "max_num_neighbors must be set"
        max_num_neighbors_tensor = torch.full_like(n_node, fill_value=max_num_neighbors)
        (
            edge_index,
            edge_vectors,
            unit_shifts,
            batch_num_edges,
        ) = graph_feat.batch_compute_pbc_radius_graph(
            positions=positions.contiguous(),
            cells=cell,
            pbcs=pbc,
            radius=torch.tensor([self.radius], device=device),
            max_number_neighbors=max_num_neighbors_tensor,
            n_node=n_node,
            node_batch_index=node_batch_index,
            edge_method=edge_method,
            device=device,
        )
        senders = edge_index[0].long()
        receivers = edge_index[1].long()

        atomic_numbers = state.atomic_numbers.long()
        atom_type_embedding = torch.nn.functional.one_hot(atomic_numbers, num_classes=118)
        atomic_numbers_embedding = atom_type_embedding.to(output_dtype)

        # Create features dictionaries
        node_feats = {
            "positions": positions,
            "atomic_numbers": atomic_numbers,
            "atomic_numbers_embedding": atomic_numbers_embedding,
        }
        edge_feats = {
            "vectors": edge_vectors,
            "unit_shifts": unit_shifts.to(dtype=output_dtype),
        }
        graph_feats = {
            "cell": cell,
            "pbc": pbc,
            **_get_charge_and_spin(state),
        }
        return AtomGraphs(
            senders=senders,
            receivers=receivers,
            n_node=n_node,
            n_edge=batch_num_edges,
            node_features=node_feats,
            edge_features=edge_feats,
            system_features=graph_feats,
            node_targets={},
            edge_targets={},
            system_targets={},
            system_id=None,
            fix_atoms=None,
            tags=None,
            radius=self.radius,
            max_num_neighbors=max_num_neighbors_tensor,
        ).to(device=device, dtype=output_dtype)

    def from_precomputed_nonperiodic_gpu(
        self,
        *,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        n_node: torch.Tensor,
        node_batch_index: torch.Tensor,
        local_idx: torch.Tensor,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        n_edge: torch.Tensor,
        total_atoms: int,
        max_n_node: int,
        edge_vectors: torch.Tensor | None = None,
        total_charge: torch.Tensor | None = None,
        spin_multiplicity: torch.Tensor | None = None,
    ) -> AtomGraphs:
        """Construct a non-periodic AtomGraphs directly from pre-transferred GPU tensors."""
        assert self.radius is not None and self.max_num_neighbors is not None
        n_systems = n_node.shape[0]
        if edge_vectors is None:
            edge_vectors = positions[receivers] - positions[senders]
        node_feats: dict[str, torch.Tensor] = {
            "positions": positions,
            "atomic_numbers": atomic_numbers,
            "atom_identity": local_idx,
        }
        edge_feats = {
            "vectors": edge_vectors,
            "unit_shifts": positions.new_zeros((senders.shape[0], 3)),
        }
        graph_feats: dict[str, torch.Tensor] = {
            "cell": positions.new_zeros((n_systems, 3, 3)),
            "pbc": torch.zeros((n_systems, 3), dtype=torch.bool, device=positions.device),
        }
        if total_charge is not None and spin_multiplicity is not None:
            graph_feats["total_charge"] = total_charge
            graph_feats["spin_multiplicity"] = spin_multiplicity
        max_num_neighbors_tensor = torch.full_like(n_node, fill_value=self.max_num_neighbors)
        return AtomGraphs(
            senders=senders,
            receivers=receivers,
            n_node=n_node,
            n_edge=n_edge,
            node_features=node_feats,
            edge_features=edge_feats,
            system_features=graph_feats,
            node_targets={},
            edge_targets={},
            system_targets={},
            system_id=None,
            fix_atoms=None,
            tags=None,
            radius=self.radius,
            max_num_neighbors=max_num_neighbors_tensor,
            _batch_total_n_node=total_atoms,
            _node_batch_index=node_batch_index,
            _all_nonperiodic=True,
            _max_n_node=max_n_node,
        )

    def is_compatible_with(self, other: AbstractAtomsAdapter):
        """Check if this AtomsConstructor is compatible with another and print incompatibilities."""
        if not isinstance(other, ForcefieldAtomsAdapter):
            raise ValueError(f"Incompatible AtomsConstructor: {type(self)} != {type(other)}")
        errors = []
        if self.radius != other.radius:
            errors.append(f"Radius: {self.radius} != {other.radius}")
        if errors:
            error_message = "SystemConfig Incompatibilities found:\n" + "\n".join(errors)
            raise ValueError(error_message)

        return True


def _batch_info_tensors(
    atoms_list: list[ase.Atoms],
    info_key: str,
    system_level: bool = False,
) -> dict:
    """Collect tensor dicts from atoms.info[info_key] across a list and batch them.

    For system-level tensors, matches from_ase_atoms behavior: unsqueeze non-scalars
    (numel > 1) before concatenating, so cat produces [N, ...] for non-scalars
    and [N] for scalars.
    """
    dicts = [a.info.get(info_key, {}) for a in atoms_list]
    all_keys = [set(d.keys()) for d in dicts]
    keys = set().union(*all_keys)
    if not keys:
        return {}
    if any(ks != keys for ks in all_keys):
        raise ValueError(
            f"All atoms must have the same set of keys in info['{info_key}']. "
            f"Got: {[sorted(ks) for ks in all_keys]}"
        )
    out: dict = {}
    for k in keys:
        values = [d[k] for d in dicts]
        if any(v is None for v in values):
            out[k] = None
        elif system_level:
            out[k] = torch.cat([v.unsqueeze(0) if v.numel() > 1 else v for v in values], dim=0)
        else:
            out[k] = torch.cat(values, dim=0)
    return out


def _get_charge_and_spin(atoms: ase.Atoms | ts.SimState) -> dict[str, torch.Tensor]:
    out = {}
    if isinstance(atoms, ase.Atoms) and ("charge" in atoms.info or "spin" in atoms.info):
        assert "charge" in atoms.info and "spin" in atoms.info, (
            "Charge and spin must be present together"
        )

        chg, spin = atoms.info["charge"], atoms.info["spin"]
        assert isinstance(chg, (float, int)), "Charge must be a float or int"
        assert isinstance(spin, (float, int)), "Spin must be a float or int"
        out["total_charge"] = torch.tensor([chg], dtype=torch.get_default_dtype())
        out["spin_multiplicity"] = torch.tensor([spin], dtype=torch.get_default_dtype())
    elif (
        _TORCH_SIM_AVAILABLE
        and isinstance(atoms, ts.SimState)
        and (atoms.has_extras("charge") or atoms.has_extras("spin"))
        and (atoms.charge is not None or atoms.spin is not None)
    ):
        assert atoms.charge is not None and atoms.spin is not None, (
            "Charge and spin must be present together"
        )
        out["total_charge"] = atoms.charge
        out["spin_multiplicity"] = atoms.spin

    return out
