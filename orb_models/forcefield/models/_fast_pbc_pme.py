"""Fast shared-graph analytical-hybrid PME for periodic condensed-phase inference.

Eliminates:
1. The O(N^{3/2}) Kolafa-Perram direct-Ewald cutoff blowup (11-16 A -> 1.4M-2.0M pairs)
   and the redundant 2nd neighbor-list build by reusing the GNN's complete 6.0 A CSR graph.
2. Per-step PME parameter estimation, cell inversion, k-vector generation, and Green/B-spline
   dealiasing kernels when the periodic box is unchanged across MD steps.
3. Three of the four 3D inverse FFT launches by batching [phi, Ex, Ey, Ez] into one cuFFT call.
4. All NVIDIA Warp B-spline spread/gather kernels (and their stream-capture incompatibilities)
   via pure-Triton cubic B-spline spread and fused 4-channel [phi, Ex, Ey, Ez] gather kernels,
   unlocking end-to-end torch.cuda.CUDAGraph capture & replay.
5. All backward PME kernels by computing analytical direct forces and dE/dq in forward
   and attaching dE/dq to latent charges via straight-through autograd.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from orb_models.common.atoms.batch.graph_batch import AtomGraphs

_TWOPI = 2.0 * math.pi
_DEFAULT_SHARED_ALPHA = (
    0.52  # erfc(0.52 * 6.0) = 1.0e-5; optimal balance on 32^3/64^3 B-spline mesh
)
_TARGET_MESH_SPACING_A = (
    0.50  # <= 0.50 A grid spacing -> 32^3 for <=16 A boxes, 64^3 for <=32 A boxes
)


@dataclass(frozen=True, slots=True)
class _CachedReciprocalGrid:
    mesh_dimensions: tuple[int, int, int]
    alpha: float
    alpha_tensor_f32: torch.Tensor
    cell_inv_t: torch.Tensor
    k_vectors: torch.Tensor
    deconv_green: torch.Tensor
    volume_f64: torch.Tensor


_RECIP_GRID_CACHE: OrderedDict[tuple[Any, ...], _CachedReciprocalGrid] = OrderedDict()
_MAX_RECIP_CACHE = 32


def _choose_power_of_two_mesh_np(cell_f64_np: Any) -> tuple[int, int, int]:
    lengths = np.linalg.norm(cell_f64_np, axis=2).max(axis=0)
    dims = []
    for length in lengths:
        raw = max(16.0, float(length) / _TARGET_MESH_SPACING_A)
        dims.append(int(2 ** math.ceil(math.log2(raw))))
    return (dims[0], dims[1], dims[2])


def _compute_reciprocal_grid_torch(
    cell_det: torch.Tensor,
    *,
    cell_f64_np: Any,
    mesh_dims: tuple[int, int, int],
    alpha: float,
    spline_order: int,
    is_batch: bool,
) -> _CachedReciprocalGrid:
    """Compute cell_inv_t, k_vectors, B-spline-deconvolved Green's function, and volume in CPU float64."""
    device = cell_det.device
    dtype = cell_det.dtype
    n_systems = cell_det.shape[0]
    cinv_np = np.linalg.inv(cell_f64_np)  # [B, 3, 3]
    vol_np = np.abs(np.linalg.det(cell_f64_np)).reshape(n_systems)  # [B]
    cinv_t_np = np.ascontiguousarray(np.swapaxes(cinv_np, -1, -2))
    recip_t_np = _TWOPI * cinv_t_np  # [B, 3, 3]

    nx, ny, nz = mesh_dims
    fx = np.fft.fftfreq(nx, d=1.0)
    fy = np.fft.fftfreq(ny, d=1.0)
    fz = np.fft.rfftfreq(nz, d=1.0)

    gx, gy, gz = np.meshgrid(fx * nx, fy * ny, fz * nz, indexing="ij")
    miller = np.stack([gx, gy, gz], axis=-1).reshape(1, -1, 3)  # [1, M, 3]
    k_vec_np = np.matmul(miller, recip_t_np).reshape(n_systems, nx, ny, nz // 2 + 1, 3)
    k_sq_np = np.sum(k_vec_np * k_vec_np, axis=-1)

    vol_view = vol_np.reshape(n_systems, 1, 1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        green_np = np.where(
            k_sq_np >= 1e-10,
            (_TWOPI / vol_view)
            * np.exp(-k_sq_np / (4.0 * alpha * alpha))
            / np.maximum(k_sq_np, 1e-12),
            0.0,
        )
    green_np[:, 0, 0, 0] = 0.0

    sinc_prod = np.sinc(fx)[:, None, None] * np.sinc(fy)[None, :, None] * np.sinc(fz)[None, None, :]
    sf_sq_np = np.square(np.maximum(np.power(sinc_prod, spline_order), 1e-10))[None, ...]
    deconv_np = green_np / sf_sq_np

    np_out_dtype = np.float64 if dtype == torch.float64 else np.float32
    if not is_batch:
        k_vec_np = k_vec_np[0]
        deconv_np = deconv_np[0]

    cell_inv_t = torch.from_numpy(cinv_t_np.astype(np_out_dtype, copy=False)).to(device=device)
    k_vec_out = torch.from_numpy(np.ascontiguousarray(k_vec_np, dtype=np_out_dtype)).to(
        device=device
    )
    deconv_out = torch.from_numpy(np.ascontiguousarray(deconv_np, dtype=np_out_dtype)).to(
        device=device
    )
    volume_f64 = torch.from_numpy(np.ascontiguousarray(vol_np, dtype=np.float64)).to(device=device)
    alpha_f32 = torch.full((n_systems,), alpha, device=device, dtype=torch.float32)
    return _CachedReciprocalGrid(
        mesh_dimensions=mesh_dims,
        alpha=alpha,
        alpha_tensor_f32=alpha_f32,
        cell_inv_t=cell_inv_t,
        k_vectors=k_vec_out,
        deconv_green=deconv_out,
        volume_f64=volume_f64,
    )


def _get_cached_reciprocal_grid(
    cell_3d: torch.Tensor,
    *,
    alpha: float,
    spline_order: int,
    is_batch: bool,
    cell_bytes_hint: bytes | None = None,
    mesh_dims_override: tuple[int, int, int] | None = None,
) -> _CachedReciprocalGrid:
    cell_det = cell_3d.detach().contiguous()
    cell_np_cached: Any = None
    if cell_bytes_hint is not None:
        cell_cpu_bytes = cell_bytes_hint
    else:
        cell_np_cached = cell_det.cpu().numpy()
        cell_cpu_bytes = cell_np_cached.tobytes()
    n_systems = cell_det.shape[0]
    key = (
        cell_det.device.type,
        cell_det.device.index,
        cell_det.dtype,
        n_systems,
        is_batch,
        spline_order,
        alpha,
        mesh_dims_override,
        cell_cpu_bytes,
    )
    cached = _RECIP_GRID_CACHE.get(key)
    if cached is not None:
        _RECIP_GRID_CACHE.move_to_end(key)
        return cached

    if cell_np_cached is None:
        if cell_det.dtype == torch.float32 and len(cell_cpu_bytes) == n_systems * 9 * 4:
            cell_f64_np = (
                np.frombuffer(cell_cpu_bytes, dtype=np.float32)
                .reshape(n_systems, 3, 3)
                .astype(np.float64)
            )
        else:
            cell_f64_np = cell_det.cpu().numpy().astype(np.float64)
    else:
        cell_f64_np = cell_np_cached.astype(np.float64)

    mesh_dims = (
        mesh_dims_override
        if mesh_dims_override is not None
        else _choose_power_of_two_mesh_np(cell_f64_np)
    )
    entry = _compute_reciprocal_grid_torch(
        cell_det,
        cell_f64_np=cell_f64_np,
        mesh_dims=mesh_dims,
        alpha=alpha,
        spline_order=spline_order,
        is_batch=is_batch,
    )
    _RECIP_GRID_CACHE[key] = entry
    if len(_RECIP_GRID_CACHE) > _MAX_RECIP_CACHE:
        _RECIP_GRID_CACHE.popitem(last=False)
    return entry


class _StraightThroughChargeGrad(torch.autograd.Function):
    """Attach analytical per-atom dE/dq to per-system electrostatic energy."""

    @staticmethod
    def forward(
        ctx: Any,
        sys_energy: torch.Tensor,
        scaled_charges: torch.Tensor,
        charge_grad: torch.Tensor,
        batch_idx: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(charge_grad)
        ctx.batch_idx = batch_idx
        return sys_energy

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_sys_energy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        (charge_grad,) = ctx.saved_tensors
        if ctx.batch_idx is not None:
            scale = grad_sys_energy.index_select(0, ctx.batch_idx).to(charge_grad.dtype)
        else:
            scale = grad_sys_energy.reshape(1).to(charge_grad.dtype)
        return grad_sys_energy, charge_grad * scale, None, None


if HAS_TRITON:

    @triton.jit
    def _bspline4_1d(t, idx):
        t2 = t * t
        t3 = t2 * t
        v = 1.0 - t
        w0 = (v * v * v) * (1.0 / 6.0)
        w1 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0)
        w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0)
        w3 = t3 * (1.0 / 6.0)
        return tl.where(idx == 0, w0, tl.where(idx == 1, w1, tl.where(idx == 2, w2, w3)))

    @triton.jit
    def _triton_bspline4_spread_kernel(
        pos_ptr,
        q_ptr,
        cell_inv_t_ptr,
        batch_idx_ptr,
        mesh_ptr,
        NX: tl.constexpr,
        NY: tl.constexpr,
        NZ: tl.constexpr,
        HAS_BATCH: tl.constexpr,
    ):
        """Pure-Triton cubic B-spline charge spread across 64 stencil points per atom."""
        atom = tl.program_id(0)
        tid = tl.arange(0, 64)

        bi = tl.load(batch_idx_ptr + atom) if HAS_BATCH else 0
        px = tl.load(pos_ptr + atom * 3 + 0).to(tl.float32)
        py = tl.load(pos_ptr + atom * 3 + 1).to(tl.float32)
        pz = tl.load(pos_ptr + atom * 3 + 2).to(tl.float32)
        qi = tl.load(q_ptr + atom).to(tl.float32)

        c_base = cell_inv_t_ptr + bi * 9
        fx = (
            tl.load(c_base + 0) * px + tl.load(c_base + 1) * py + tl.load(c_base + 2) * pz
        ) * float(NX)
        fy = (
            tl.load(c_base + 3) * px + tl.load(c_base + 4) * py + tl.load(c_base + 5) * pz
        ) * float(NY)
        fz = (
            tl.load(c_base + 6) * px + tl.load(c_base + 7) * py + tl.load(c_base + 8) * pz
        ) * float(NZ)

        bx = libdevice.floor(fx).to(tl.int32)
        by = libdevice.floor(fy).to(tl.int32)
        bz = libdevice.floor(fz).to(tl.int32)
        tx = fx - bx.to(tl.float32)
        ty = fy - by.to(tl.float32)
        tz = fz - bz.to(tl.float32)

        ix = tid >> 4
        iy = (tid >> 2) & 3
        iz = tid & 3

        w = _bspline4_1d(tx, ix) * _bspline4_1d(ty, iy) * _bspline4_1d(tz, iz)

        gx = (bx + ix - 1) & (NX - 1)
        gy = (by + iy - 1) & (NY - 1)
        gz = (bz + iz - 1) & (NZ - 1)

        g_off = (((bi * NX + gx) * NY + gy) * NZ + gz) if HAS_BATCH else ((gx * NY + gy) * NZ + gz)
        tl.atomic_add(mesh_ptr + g_off, qi * w, mask=(w > 0.0))

    @triton.jit
    def _triton_bspline4_gather4_kernel(
        pos_ptr,
        q_ptr,
        cell_inv_t_ptr,
        batch_idx_ptr,
        packed_ptr,
        raw_phi_ptr,
        efield_ptr,
        NX: tl.constexpr,
        NY: tl.constexpr,
        NZ: tl.constexpr,
        COMPUTE_FORCES: tl.constexpr,
        HAS_BATCH: tl.constexpr,
    ):
        """Atomic-free fused 4-channel [phi, Ex, Ey, Ez] cubic B-spline gather."""
        atom = tl.program_id(0)
        tid = tl.arange(0, 64)

        bi = tl.load(batch_idx_ptr + atom) if HAS_BATCH else 0
        px = tl.load(pos_ptr + atom * 3 + 0).to(tl.float32)
        py = tl.load(pos_ptr + atom * 3 + 1).to(tl.float32)
        pz = tl.load(pos_ptr + atom * 3 + 2).to(tl.float32)

        c_base = cell_inv_t_ptr + bi * 9
        fx = (
            tl.load(c_base + 0) * px + tl.load(c_base + 1) * py + tl.load(c_base + 2) * pz
        ) * float(NX)
        fy = (
            tl.load(c_base + 3) * px + tl.load(c_base + 4) * py + tl.load(c_base + 5) * pz
        ) * float(NY)
        fz = (
            tl.load(c_base + 6) * px + tl.load(c_base + 7) * py + tl.load(c_base + 8) * pz
        ) * float(NZ)

        bx = libdevice.floor(fx).to(tl.int32)
        by = libdevice.floor(fy).to(tl.int32)
        bz = libdevice.floor(fz).to(tl.int32)
        tx = fx - bx.to(tl.float32)
        ty = fy - by.to(tl.float32)
        tz = fz - bz.to(tl.float32)

        ix = tid >> 4
        iy = (tid >> 2) & 3
        iz = tid & 3

        w = _bspline4_1d(tx, ix) * _bspline4_1d(ty, iy) * _bspline4_1d(tz, iz)

        gx = (bx + ix - 1) & (NX - 1)
        gy = (by + iy - 1) & (NY - 1)
        gz = (bz + iz - 1) & (NZ - 1)

        s_chan: tl.constexpr = NX * NY * NZ
        n_ch: tl.constexpr = 4 if COMPUTE_FORCES else 1
        base_sys = bi * (n_ch * s_chan) if HAS_BATCH else 0
        g_idx = base_sys + (gx * NY + gy) * NZ + gz

        phi_val = tl.sum(tl.load(packed_ptr + g_idx).to(tl.float32) * w, axis=0)
        tl.store(raw_phi_ptr + atom, phi_val)

        if COMPUTE_FORCES:
            qi = tl.load(q_ptr + atom).to(tl.float32)
            ex = qi * tl.sum(tl.load(packed_ptr + g_idx + s_chan).to(tl.float32) * w, axis=0)
            ey = qi * tl.sum(tl.load(packed_ptr + g_idx + 2 * s_chan).to(tl.float32) * w, axis=0)
            ez = qi * tl.sum(tl.load(packed_ptr + g_idx + 3 * s_chan).to(tl.float32) * w, axis=0)
            tl.store(efield_ptr + atom * 3 + 0, ex)
            tl.store(efield_ptr + atom * 3 + 1, ey)
            tl.store(efield_ptr + atom * 3 + 2, ez)

    @triton.jit
    def _csr_ewald_real_and_corr_kernel(
        receivers_ptr,
        vec_ptr,
        q_ptr,
        row_ptr,
        raw_phi_ptr,
        efield_ptr,
        vol_f64_ptr,
        qtot_f64_ptr,
        batch_idx_ptr,
        alpha_val,
        cutoff_sq_val,
        sys_e_f64_ptr,
        f_out_ptr,
        dq_out_ptr,
        N,
        COMPUTE_FORCES: tl.constexpr,
        HAS_BATCH: tl.constexpr,
    ):
        """Fused per-atom CSR real-space erfc + reciprocal phi/E gather + self/background corrections."""
        pid = tl.program_id(0)
        idx = pid * 64 + tl.arange(0, 64)
        mask = idx < N

        start = tl.load(row_ptr + idx, mask=mask, other=0)
        end = tl.load(row_ptr + idx + 1, mask=mask, other=0)
        deg = end - start
        max_deg = tl.max(deg, axis=0)

        qi = tl.load(q_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        qi_f64 = qi.to(tl.float64)
        phi_i = tl.load(raw_phi_ptr + idx, mask=mask, other=0.0).to(tl.float64)

        if HAS_BATCH:
            bi = tl.load(batch_idx_ptr + idx, mask=mask, other=0)
            vol = tl.load(vol_f64_ptr + bi, mask=mask, other=1.0)
            qtot = tl.load(qtot_f64_ptr + bi, mask=mask, other=0.0)
        else:
            vol = tl.load(vol_f64_ptr)
            qtot = tl.load(qtot_f64_ptr)

        two_over_sqrt_pi = 1.1283791670955126
        one_over_sqrt_pi_f64 = 0.5641895835477563
        pi_f64 = 3.141592653589793
        alpha_f32 = tl.full((), alpha_val, tl.float32)
        alpha_f64 = tl.full((), alpha_val, tl.float64)
        cutoff_sq = tl.full((), cutoff_sq_val, tl.float32)

        acc_pot_f64 = tl.zeros((64,), dtype=tl.float64)
        acc_fx = tl.zeros((64,), dtype=tl.float32)
        acc_fy = tl.zeros((64,), dtype=tl.float32)
        acc_fz = tl.zeros((64,), dtype=tl.float32)

        for k in range(max_deg):
            active = mask & (k < deg)
            e_idx = start + k
            rj = tl.load(receivers_ptr + e_idx, mask=active, other=0)
            qj = tl.load(q_ptr + rj, mask=active, other=0.0).to(tl.float32)

            vx = tl.load(vec_ptr + e_idx * 3 + 0, mask=active, other=100.0).to(tl.float32)
            vy = tl.load(vec_ptr + e_idx * 3 + 1, mask=active, other=0.0).to(tl.float32)
            vz = tl.load(vec_ptr + e_idx * 3 + 2, mask=active, other=0.0).to(tl.float32)

            r2 = vx * vx + vy * vy + vz * vz
            valid_r = active & (r2 > 1e-16) & (r2 < cutoff_sq)
            inv_r = tl.rsqrt(tl.where(valid_r, r2, 1.0))
            r = r2 * inv_r

            u = alpha_f32 * r
            erfc_u = libdevice.erfc(u)
            term_e = tl.where(valid_r, qj * erfc_u * inv_r, 0.0)
            acc_pot_f64 += term_e.to(tl.float64)

            if COMPUTE_FORCES:
                f_mag = tl.where(
                    valid_r,
                    qj
                    * inv_r
                    * inv_r
                    * (erfc_u * inv_r + two_over_sqrt_pi * alpha_f32 * tl.exp(-u * u)),
                    0.0,
                )
                acc_fx -= f_mag * vx
                acc_fy -= f_mag * vy
                acc_fz -= f_mag * vz

        # Combine real-space + reciprocal potential - self - background in float64
        e_real_i = 0.5 * qi_f64 * acc_pot_f64
        e_rec_i = qi_f64 * phi_i
        e_self_i = (alpha_f64 * one_over_sqrt_pi_f64) * qi_f64 * qi_f64
        inv_2a2v = pi_f64 / (2.0 * alpha_f64 * alpha_f64 * vol)
        e_bg_i = qi_f64 * qtot * inv_2a2v
        e_tot_i = tl.where(mask, e_real_i + e_rec_i - e_self_i - e_bg_i, 0.0)
        tl.store(sys_e_f64_ptr + idx, e_tot_i, mask=mask)

        # Analytical dE/dq_i = V_real_i + 2*phi_i - 2*(alpha/sqrt(pi))*qi - (pi/(alpha^2*V))*Q_tot
        dq_i = (
            acc_pot_f64
            + 2.0 * phi_i
            - 2.0 * (alpha_f64 * one_over_sqrt_pi_f64) * qi_f64
            - 2.0 * inv_2a2v * qtot
        ).to(tl.float32)
        tl.store(dq_out_ptr + idx, dq_i, mask=mask)

        if COMPUTE_FORCES:
            ex = tl.load(efield_ptr + idx * 3 + 0, mask=mask, other=0.0).to(tl.float32)
            ey = tl.load(efield_ptr + idx * 3 + 1, mask=mask, other=0.0).to(tl.float32)
            ez = tl.load(efield_ptr + idx * 3 + 2, mask=mask, other=0.0).to(tl.float32)
            # interp_efield is already weighted by q_i, so 2 * interp_efield is F_rec
            tl.store(f_out_ptr + idx * 3 + 0, qi * acc_fx + 2.0 * ex, mask=mask)
            tl.store(f_out_ptr + idx * 3 + 1, qi * acc_fy + 2.0 * ey, mask=mask)
            tl.store(f_out_ptr + idx * 3 + 2, qi * acc_fz + 2.0 * ez, mask=mask)


def try_fast_shared_pbc_pme(
    scaled_charges: torch.Tensor,
    batch: AtomGraphs,
    *,
    spline_order: int = 4,
    compute_forces: bool = True,
    compute_stress: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Evaluate periodic PME reusing the GNN's complete 6.0 A CSR neighbor list.

    Returns ``(per_system_energy, direct_pme_forces)`` or ``None`` when ineligible.
    """
    if (
        not HAS_TRITON
        or spline_order != 4
        or compute_stress
        or not scaled_charges.is_cuda
        or torch.compiler.is_compiling()
        or getattr(batch, "_all_periodic", None) is not True
        or getattr(batch, "_gnn_edges_complete", None) is not True
        or float(batch.radius) < 5.8
    ):
        return None

    positions = batch.node_features.get("strained_positions", batch.node_features["positions"])
    if positions.dtype != torch.float32:
        return None
    if not compute_forces and positions.requires_grad and torch.is_grad_enabled():
        return None

    row_ptr = getattr(batch, "_neighbor_ptr", None)
    edge_vectors = batch.edge_features.get("vectors")
    if row_ptr is None or edge_vectors is None:
        return None

    n_atoms = positions.shape[0]
    cell = batch.system_features.get("strained_cell", batch.system_features["cell"])
    cell_3d = cell.view(-1, 3, 3) if cell.dim() == 2 else cell
    n_systems = cell_3d.shape[0]
    if n_atoms == 0:
        return positions.new_zeros((n_systems,)), (
            positions.new_zeros((0, 3)) if compute_forces else None
        )

    is_batch = n_systems > 1
    b_idx_i32 = (
        batch.node_batch_index.to(device=positions.device, dtype=torch.int32).contiguous()
        if is_batch
        else None
    )
    b_idx_long = (
        batch.node_batch_index.to(device=positions.device, dtype=torch.long) if is_batch else None
    )

    cg_recip = getattr(batch, "_cg_recip_grid", None)
    if cg_recip is not None:
        grid_cache = cg_recip
    else:
        raw_cell = batch.system_features["cell"]
        cell_bytes_hint: bytes | None = None
        if (
            (
                "strained_cell" not in batch.system_features
                or batch.system_features["strained_cell"] is raw_cell
            )
            and getattr(batch, "_cell_bytes_ver", None) == (id(raw_cell), raw_cell._version)
            and getattr(batch, "_cell_bytes", None) is not None
        ):
            cell_bytes_hint = batch._cell_bytes

        grid_cache = _get_cached_reciprocal_grid(
            cell_3d,
            alpha=_DEFAULT_SHARED_ALPHA,
            spline_order=spline_order,
            is_batch=is_batch,
            cell_bytes_hint=cell_bytes_hint,
        )

    mesh_dims = grid_cache.mesh_dimensions
    nx, ny, nz = mesh_dims
    pos_det = positions.detach().contiguous()
    pos_spline = getattr(batch, "_pme_wrapped_positions", None)
    if pos_spline is None:
        pos_spline = pos_det
    else:
        pos_spline = pos_spline.detach().contiguous()
    q_det = scaled_charges.detach().contiguous()

    # 1. Pure-Triton cubic B-spline charge spread onto 3D mesh (zero Warp dependency!)
    mesh_shape = (n_systems, nx, ny, nz) if is_batch else (nx, ny, nz)
    mesh_grid = torch.zeros(mesh_shape, device=positions.device, dtype=torch.float32)
    _triton_bspline4_spread_kernel[(n_atoms,)](
        pos_spline,
        q_det,
        grid_cache.cell_inv_t,
        b_idx_i32 if b_idx_i32 is not None else mesh_grid,
        mesh_grid,
        NX=nx,
        NY=ny,
        NZ=nz,
        HAS_BATCH=is_batch,
        num_warps=2,
    )

    # 2. Forward 3D rFFT + fused Green/B-spline dealiasing multiply
    fft_dims = (1, 2, 3) if is_batch else (0, 1, 2)
    mesh_fft = torch.fft.rfftn(mesh_grid, norm="backward", dim=fft_dims)
    conv_phi = mesh_fft * grid_cache.deconv_green

    # 3. Single batched 4-channel inverse rFFT for [phi, Ex, Ey, Ez]
    if compute_forces:
        kv = grid_cache.k_vectors
        neg_ik_conv = (-1j * kv) * conv_phi.unsqueeze(-1)
        if is_batch:
            packed_fft = torch.cat(
                [conv_phi.unsqueeze(1), neg_ik_conv.permute(0, 4, 1, 2, 3)], dim=1
            )
            packed_real = (
                torch.fft.irfftn(packed_fft, norm="forward", s=mesh_dims, dim=(2, 3, 4))
                .to(torch.float32)
                .contiguous()
            )
        else:
            packed_fft = torch.cat([conv_phi.unsqueeze(0), neg_ik_conv.permute(3, 0, 1, 2)], dim=0)
            packed_real = (
                torch.fft.irfftn(packed_fft, norm="forward", s=mesh_dims, dim=(1, 2, 3))
                .to(torch.float32)
                .contiguous()
            )
    else:
        packed_real = (
            torch.fft.irfftn(conv_phi, norm="forward", s=mesh_dims, dim=fft_dims)
            .to(torch.float32)
            .contiguous()
        )

    # 4. Atomic-free fused 4-channel [phi, Ex, Ey, Ez] cubic B-spline gather
    raw_phi = torch.empty(n_atoms, device=positions.device, dtype=torch.float32)
    interp_efield = (
        torch.empty((n_atoms, 3), device=positions.device, dtype=torch.float32)
        if compute_forces
        else pos_det
    )
    _triton_bspline4_gather4_kernel[(n_atoms,)](
        pos_spline,
        q_det,
        grid_cache.cell_inv_t,
        b_idx_i32 if b_idx_i32 is not None else raw_phi,
        packed_real,
        raw_phi,
        interp_efield,
        NX=nx,
        NY=ny,
        NZ=nz,
        COMPUTE_FORCES=compute_forces,
        HAS_BATCH=is_batch,
        num_warps=2,
    )

    # 5. Per-system total scaled charge in float64 (for non-neutral background term)
    if is_batch:
        assert b_idx_long is not None
        qtot_f64 = torch.zeros(n_systems, device=positions.device, dtype=torch.float64)
        qtot_f64.scatter_add_(0, b_idx_long, q_det.double())
    else:
        qtot_f64 = q_det.double().sum().reshape(1)

    # 6. Single fused CSR Triton pass: real-space erfc (< batch.radius) + self/bg + reciprocal combine
    atom_e_f64 = torch.empty(n_atoms, device=positions.device, dtype=torch.float64)
    f_out = (
        torch.empty((n_atoms, 3), device=positions.device, dtype=torch.float32)
        if compute_forces
        else pos_det
    )
    dq_out = torch.empty(n_atoms, device=positions.device, dtype=torch.float32)
    row_ptr_i32 = row_ptr if row_ptr.dtype == torch.int32 else row_ptr.to(torch.int32)
    recv_c = batch.receivers.contiguous()
    vec_c = edge_vectors.detach().contiguous()
    r_cut = float(batch.radius)

    grid = ((n_atoms + 63) // 64,)
    _csr_ewald_real_and_corr_kernel[grid](
        recv_c,
        vec_c,
        q_det,
        row_ptr_i32,
        raw_phi,
        interp_efield,
        grid_cache.volume_f64,
        qtot_f64,
        b_idx_i32 if b_idx_i32 is not None else row_ptr_i32,
        float(grid_cache.alpha),
        r_cut * r_cut,
        atom_e_f64,
        f_out,
        dq_out,
        n_atoms,
        COMPUTE_FORCES=compute_forces,
        HAS_BATCH=is_batch,
        num_warps=2,
    )

    if is_batch:
        assert b_idx_long is not None
        sys_e_f64 = torch.zeros(n_systems, device=positions.device, dtype=torch.float64)
        sys_e_f64.scatter_add_(0, b_idx_long, atom_e_f64)
    else:
        sys_e_f64 = atom_e_f64.sum().reshape(1)

    sys_energy = sys_e_f64.to(positions.dtype)
    if scaled_charges.requires_grad:
        sys_energy = _StraightThroughChargeGrad.apply(
            sys_energy, scaled_charges, dq_out, b_idx_long
        )
    return sys_energy, (f_out if compute_forces else None)
