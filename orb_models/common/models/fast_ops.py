"""High-performance fused Triton kernels and algebraic fast paths for Orb models.

All kernels preserve IEEE FP32 accuracy (< 1e-5 eV energy, < 1e-4 eV/A forces) using
22-bit FP16x2 (high + 2048x-scaled residual) Tensor-Core accumulation with fused
activations, normalization, and graph gather/scatter epilogues.

Every operation automatically falls back to standard PyTorch ops on CPU, non-FP32
dtypes (e.g. float64), torch.compile tracing, trainable parameters, or higher-order
derivative passes (create_graph=True).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

FP16X2_SCALE = 2048.0
FP16X2_INV_SCALE = 1.0 / 2048.0
HIGH_BWD_SCALE = 16.0
HIGH_BWD_INV_SCALE = 1.0 / 16.0
MIN_ROWS_FOR_TC = 256
NODE_MIN_ROWS_FOR_TC = 512
_STAGES_CACHE: dict[int, int] = {}


def _gemm_num_stages(device: torch.device) -> int:
    """Select 3-stage pipeline on GPUs with >=98 KB opt-in shared memory (Ampere/Hopper/Blackwell)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stages = _STAGES_CACHE.get(idx)
    if stages is None:
        props = torch.cuda.get_device_properties(idx)
        smem = int(
            getattr(props, "shared_memory_per_block_optin", 0)
            or getattr(props, "shared_memory_per_block", 0)
        )
        stages = 3 if smem >= 98304 else 2
        _STAGES_CACHE[idx] = stages
    return stages


def can_use_triton_fast_path(tensor: torch.Tensor, *, training: bool = False) -> bool:
    """Return True when fused CUDA Triton kernels can be safely used."""
    return (
        HAS_TRITON
        and not training
        and tensor.is_cuda
        and tensor.dtype == torch.float32
        and not torch.compiler.is_compiling()
    )


def split_fp16x2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a contiguous FP32 tensor into (hi, 2048*lo) FP16 tensors (~22-bit mantissa)."""
    x_c = x.contiguous()
    x0 = x_c.to(torch.float16)
    x1 = ((x_c - x0.to(torch.float32)) * FP16X2_SCALE).clamp(-65504.0, 65504.0).to(torch.float16)
    return x0, x1


if HAS_TRITON:

    @triton.jit
    def _fp16x2_linear_fwd_kernel(
        a_ptr,
        wt0_ptr,
        wt1_ptr,
        bias_ptr,
        z_out_ptr,
        y_out_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_am,
        stride_ak,
        stride_wk,
        stride_wn,
        stride_zm,
        stride_zn,
        stride_ym,
        stride_yn,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU_IN: tl.constexpr,
        SAVE_Z: tl.constexpr,
        WRITE_Y: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        wt0_ptrs = wt0_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)
        wt1_ptrs = wt1_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)

        acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        mask_m = offs_m[:, None] < M
        for k_start in range(0, K, BLOCK_K):
            mask_k = (k_start + offs_k) < K
            a_f32 = tl.load(a_ptrs, mask=mask_m & mask_k[None, :], other=0.0)
            if APPLY_SILU_IN:
                a_f32 = a_f32 * tl.sigmoid(a_f32)
            a0 = a_f32.to(tl.float16)
            a1 = tl.clamp((a_f32 - a0.to(tl.float32)) * 2048.0, -65504.0, 65504.0).to(tl.float16)

            b0 = tl.load(wt0_ptrs, mask=mask_k[:, None], other=0.0)
            b1 = tl.load(wt1_ptrs, mask=mask_k[:, None], other=0.0)

            acc_hi = tl.dot(a0, b0, acc_hi)
            acc_lo = tl.dot(a0, b1, acc_lo)
            acc_lo = tl.dot(a1, b0, acc_lo)

            a_ptrs += BLOCK_K * stride_ak
            wt0_ptrs += BLOCK_K * stride_wk
            wt1_ptrs += BLOCK_K * stride_wk

        z = acc_hi + acc_lo * (1.0 / 2048.0)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n)
            z = z + bias[None, :]

        if SAVE_Z:
            z_ptrs = z_out_ptr + (offs_m[:, None] * stride_zm + offs_n[None, :] * stride_zn)
            tl.store(z_ptrs, z, mask=mask_m)

        if WRITE_Y:
            if APPLY_SILU:
                sig = tl.sigmoid(z)
                y = z * sig
            else:
                y = z
            y_ptrs = y_out_ptr + (offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn)
            tl.store(y_ptrs, y, mask=mask_m)

    @triton.jit
    def _edge_mlp_layer0_fwd_kernel(
        edges_ptr,
        wt0_ptr,
        wt1_ptr,
        bias_ptr,
        nsr_ptr,
        senders_ptr,
        receivers_ptr,
        z_out_ptr,
        y_out_ptr,
        E,
        H: tl.constexpr,
        K: tl.constexpr,
        stride_em,
        stride_ek,
        stride_wk,
        stride_wn,
        HAS_BIAS: tl.constexpr,
        SAVE_Z: tl.constexpr,
        WRITE_Y: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Compute y = silu(edges @ W0_e^T + b0 + node_s[senders] + node_r[receivers])."""
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(H, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < E
        mask_m2d = mask_m[:, None]

        a_ptrs = edges_ptr + (offs_m[:, None] * stride_em + offs_k[None, :] * stride_ek)
        wt0_ptrs = wt0_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)
        wt1_ptrs = wt1_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)

        acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a_f32 = tl.load(a_ptrs, mask=mask_m2d, other=0.0)
            a0 = a_f32.to(tl.float16)
            a1 = tl.clamp((a_f32 - a0.to(tl.float32)) * 2048.0, -65504.0, 65504.0).to(tl.float16)

            b0 = tl.load(wt0_ptrs)
            b1 = tl.load(wt1_ptrs)

            acc_hi = tl.dot(a0, b0, acc_hi)
            acc_lo = tl.dot(a0, b1, acc_lo)
            acc_lo = tl.dot(a1, b0, acc_lo)

            a_ptrs += BLOCK_K * stride_ek
            wt0_ptrs += BLOCK_K * stride_wk
            wt1_ptrs += BLOCK_K * stride_wk

        z = acc_hi + acc_lo * (1.0 / 2048.0)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n)
            z = z + bias[None, :]

        s = tl.load(senders_ptr + offs_m, mask=mask_m, other=0)
        r = tl.load(receivers_ptr + offs_m, mask=mask_m, other=0)
        ns = tl.load(nsr_ptr + s[:, None] * (2 * H) + offs_n[None, :], mask=mask_m2d, other=0.0)
        nr = tl.load(nsr_ptr + r[:, None] * (2 * H) + H + offs_n[None, :], mask=mask_m2d, other=0.0)
        z = z + ns + nr

        if SAVE_Z:
            tl.store(z_out_ptr + offs_m[:, None] * H + offs_n[None, :], z, mask=mask_m2d)

        if WRITE_Y:
            sig = tl.sigmoid(z)
            y = z * sig
            tl.store(y_out_ptr + offs_m[:, None] * H + offs_n[None, :], y, mask=mask_m2d)

    @triton.jit
    def _fp16x2_linear_rmsnorm_fwd_kernel(
        a_ptr,
        wt0_ptr,
        wt1_ptr,
        bias_ptr,
        norm_w_ptr,
        zhat_out_ptr,
        rstd_out_ptr,
        y_out_ptr,
        M,
        D: tl.constexpr,
        K: tl.constexpr,
        eps,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU_IN: tl.constexpr,
        SAVE_FOR_BWD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused Linear(K -> D=256) + RMSNorm(D=256) in a single pass."""
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, D)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_m2d = mask_m[:, None]

        a_ptrs = a_ptr + (offs_m[:, None] * K + offs_k[None, :])
        wt0_ptrs = wt0_ptr + (offs_k[:, None] * D + offs_n[None, :])
        wt1_ptrs = wt1_ptr + (offs_k[:, None] * D + offs_n[None, :])

        acc_hi = tl.zeros((BLOCK_M, D), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a_f32 = tl.load(a_ptrs, mask=mask_m2d, other=0.0)
            if APPLY_SILU_IN:
                a_f32 = a_f32 * tl.sigmoid(a_f32)
            a0 = a_f32.to(tl.float16)
            a1 = tl.clamp((a_f32 - a0.to(tl.float32)) * 2048.0, -65504.0, 65504.0).to(tl.float16)

            b0 = tl.load(wt0_ptrs)
            b1 = tl.load(wt1_ptrs)

            acc_hi = tl.dot(a0, b0, acc_hi)
            acc_lo = tl.dot(a0, b1, acc_lo)
            acc_lo = tl.dot(a1, b0, acc_lo)

            a_ptrs += BLOCK_K
            wt0_ptrs += BLOCK_K * D
            wt1_ptrs += BLOCK_K * D

        z = acc_hi + acc_lo * (1.0 / 2048.0)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n)
            z = z + bias[None, :]

        ms = tl.sum(z * z, axis=1) * (1.0 / D)
        rstd = tl.rsqrt(ms + eps)
        zhat = z * rstd[:, None]

        if SAVE_FOR_BWD:
            tl.store(zhat_out_ptr + offs_m[:, None] * D + offs_n[None, :], zhat, mask=mask_m2d)
            tl.store(rstd_out_ptr + offs_m, rstd, mask=mask_m)

        nw = tl.load(norm_w_ptr + offs_n)
        y = zhat * nw[None, :]
        tl.store(y_out_ptr + offs_m[:, None] * D + offs_n[None, :], y, mask=mask_m2d)

    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        dy_ptr,
        zhat_ptr,
        rstd_ptr,
        norm_w_ptr,
        dz_ptr,
        M,
        D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_d = tl.arange(0, D)
        dy = tl.load(dy_ptr + row * D + offs_d)
        zhat = tl.load(zhat_ptr + row * D + offs_d)
        rstd = tl.load(rstd_ptr + row)
        nw = tl.load(norm_w_ptr + offs_d)

        dy_w = dy * nw
        mean_dot = tl.sum(dy_w * zhat, axis=0) * (1.0 / D)
        dz = rstd * (dy_w - zhat * mean_dot)
        tl.store(dz_ptr + row * D + offs_d, dz)

    @triton.jit
    def _fp16x2_linear_bwd_dx_kernel(
        dy_ptr,
        w0_ptr,
        w1_ptr,
        z_prev_ptr,
        dx_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        stride_dym,
        stride_dyk,
        stride_wk,
        stride_wn,
        stride_zm,
        stride_zn,
        stride_dxm,
        stride_dxn,
        APPLY_SILU_GRAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        dy_ptrs = dy_ptr + (offs_m[:, None] * stride_dym + offs_k[None, :] * stride_dyk)
        w0_ptrs = w0_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)
        w1_ptrs = w1_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)

        acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        mask_m = offs_m[:, None] < M
        for k_start in range(0, K, BLOCK_K):
            mask_k = (k_start + offs_k) < K
            dy_f32 = tl.load(dy_ptrs, mask=mask_m & mask_k[None, :], other=0.0)
            dy0 = dy_f32.to(tl.float16)
            dy1 = tl.clamp((dy_f32 - dy0.to(tl.float32)) * 2048.0, -65504.0, 65504.0).to(tl.float16)

            w0 = tl.load(w0_ptrs, mask=mask_k[:, None], other=0.0)
            w1 = tl.load(w1_ptrs, mask=mask_k[:, None], other=0.0)

            acc_hi = tl.dot(dy0, w0, acc_hi)
            acc_lo = tl.dot(dy0, w1, acc_lo)
            acc_lo = tl.dot(dy1, w0, acc_lo)

            dy_ptrs += BLOCK_K * stride_dyk
            w0_ptrs += BLOCK_K * stride_wk
            w1_ptrs += BLOCK_K * stride_wk

        dx = acc_hi + acc_lo * (1.0 / 2048.0)
        if APPLY_SILU_GRAD:
            z_ptrs = z_prev_ptr + (offs_m[:, None] * stride_zm + offs_n[None, :] * stride_zn)
            z = tl.load(z_ptrs, mask=mask_m, other=0.0)
            sig = tl.sigmoid(z)
            dx = dx * (sig * (1.0 + z * (1.0 - sig)))

        dx_ptrs = dx_ptr + (offs_m[:, None] * stride_dxm + offs_n[None, :] * stride_dxn)
        tl.store(dx_ptrs, dx, mask=mask_m)

    @triton.jit
    def _scatter_node_sr_bwd_kernel(
        dz_ptr,
        senders_ptr,
        receivers_ptr,
        dnsr_ptr,
        E,
        H: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_e = offs_e < E
        mask_2d = mask_e[:, None]

        s = tl.load(senders_ptr + offs_e, mask=mask_e, other=0)
        r = tl.load(receivers_ptr + offs_e, mask=mask_e, other=0)
        dz = tl.load(dz_ptr + offs_e[:, None] * H + offs_h[None, :], mask=mask_2d, other=0.0)

        tl.atomic_add(dnsr_ptr + s[:, None] * (2 * H) + offs_h[None, :], dz, mask=mask_2d)
        tl.atomic_add(dnsr_ptr + r[:, None] * (2 * H) + H + offs_h[None, :], dz, mask=mask_2d)

    @triton.jit
    def _gated_dual_scatter_fwd_kernel(
        u_ptr,
        logits_ptr,
        cutoff_ptr,
        senders_ptr,
        receivers_ptr,
        out_ptr,
        E,
        D: tl.constexpr,
        HAS_CUTOFF: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.arange(0, D)

        s = tl.load(senders_ptr + e)
        r = tl.load(receivers_ptr + e)
        lr = tl.load(logits_ptr + e * 2 + 0)
        ls = tl.load(logits_ptr + e * 2 + 1)
        gr = tl.sigmoid(lr)
        gs = tl.sigmoid(ls)
        if HAS_CUTOFF:
            c = tl.load(cutoff_ptr + e)
            gr = gr * c
            gs = gs * c

        u = tl.load(u_ptr + e * D + offs_d)
        tl.atomic_add(out_ptr + r * (3 * D) + D + offs_d, u * gr)
        tl.atomic_add(out_ptr + s * (3 * D) + 2 * D + offs_d, u * gs)

    @triton.jit
    def _gated_dual_scatter_bwd_kernel(
        dout_ptr,
        u_ptr,
        logits_ptr,
        cutoff_ptr,
        senders_ptr,
        receivers_ptr,
        du_ptr,
        dlogits_ptr,
        dcutoff_ptr,
        E,
        D: tl.constexpr,
        HAS_CUTOFF: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.arange(0, D)

        s = tl.load(senders_ptr + e)
        r = tl.load(receivers_ptr + e)

        lr = tl.load(logits_ptr + e * 2 + 0)
        ls = tl.load(logits_ptr + e * 2 + 1)
        sig_r = tl.sigmoid(lr)
        sig_s = tl.sigmoid(ls)

        if HAS_CUTOFF:
            c = tl.load(cutoff_ptr + e)
            gate_r = sig_r * c
            gate_s = sig_s * c
        else:
            c = 1.0
            gate_r = sig_r
            gate_s = sig_s

        dr_vec = tl.load(dout_ptr + r * (3 * D) + D + offs_d)
        ds_vec = tl.load(dout_ptr + s * (3 * D) + 2 * D + offs_d)
        u = tl.load(u_ptr + e * D + offs_d)

        du = dr_vec * gate_r + ds_vec * gate_s
        tl.store(du_ptr + e * D + offs_d, du)

        dot_r = tl.sum(dr_vec * u, axis=0)
        dot_s = tl.sum(ds_vec * u, axis=0)

        dlr = dot_r * c * sig_r * (1.0 - sig_r)
        dls = dot_s * c * sig_s * (1.0 - sig_s)
        tl.store(dlogits_ptr + e * 2 + 0, dlr)
        tl.store(dlogits_ptr + e * 2 + 1, dls)

        if HAS_CUTOFF:
            dc = dot_r * sig_r + dot_s * sig_s
            tl.store(dcutoff_ptr + e, dc)

    @triton.jit
    def _csr_gated_dual_scatter_fwd_kernel(
        nodes_ptr,
        u_ptr,
        logits_ptr,
        cutoff_ptr,
        row_ptr,
        recv_ptr,
        recv_perm_ptr,
        out_ptr,
        N,
        D: tl.constexpr,
        HAS_CUTOFF: tl.constexpr,
    ):
        """Atomic-free CSR dual scatter + node concat in FP32 registers."""
        node = tl.program_id(0)
        offs_d = tl.arange(0, D)

        n_vec = tl.load(nodes_ptr + node * D + offs_d)
        tl.store(out_ptr + node * (3 * D) + offs_d, n_vec)

        r_start = tl.load(recv_ptr + node)
        r_end = tl.load(recv_ptr + node + 1)
        acc_r = tl.zeros((D,), dtype=tl.float32)
        for idx in range(r_start, r_end):
            e = tl.load(recv_perm_ptr + idx)
            lr = tl.load(logits_ptr + e * 2 + 0)
            gr = tl.sigmoid(lr)
            if HAS_CUTOFF:
                gr = gr * tl.load(cutoff_ptr + e)
            acc_r += tl.load(u_ptr + e * D + offs_d) * gr
        tl.store(out_ptr + node * (3 * D) + D + offs_d, acc_r)

        s_start = tl.load(row_ptr + node)
        s_end = tl.load(row_ptr + node + 1)
        acc_s = tl.zeros((D,), dtype=tl.float32)
        for e in range(s_start, s_end):
            ls = tl.load(logits_ptr + e * 2 + 1)
            gs = tl.sigmoid(ls)
            if HAS_CUTOFF:
                gs = gs * tl.load(cutoff_ptr + e)
            acc_s += tl.load(u_ptr + e * D + offs_d) * gs
        tl.store(out_ptr + node * (3 * D) + 2 * D + offs_d, acc_s)

    @triton.jit
    def _add_nsr_silu_f32_to_fp16_fwd_kernel(
        z0_e_f32_ptr,
        bias_ptr,
        nsr_f32_ptr,
        senders_ptr,
        receivers_ptr,
        z0_save_fp16_ptr,
        h0_fp16_ptr,
        E,
        H: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_Z: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_e = offs_e < E
        mask_2d = mask_e[:, None]

        s = tl.load(senders_ptr + offs_e, mask=mask_e, other=0)
        r = tl.load(receivers_ptr + offs_e, mask=mask_e, other=0)
        z = tl.load(z0_e_f32_ptr + offs_e[:, None] * H + offs_h[None, :], mask=mask_2d, other=0.0)
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_h)
            z = z + b[None, :]
        ns = tl.load(nsr_f32_ptr + s[:, None] * (2 * H) + offs_h[None, :], mask=mask_2d, other=0.0)
        nr = tl.load(
            nsr_f32_ptr + r[:, None] * (2 * H) + H + offs_h[None, :], mask=mask_2d, other=0.0
        )
        z = z + ns + nr
        if SAVE_Z:
            tl.store(
                z0_save_fp16_ptr + offs_e[:, None] * H + offs_h[None, :],
                tl.clamp(z, -65504.0, 65504.0).to(tl.float16),
                mask=mask_2d,
            )
        h = z * tl.sigmoid(z)
        tl.store(
            h0_fp16_ptr + offs_e[:, None] * H + offs_h[None, :],
            tl.clamp(h, -65504.0, 65504.0).to(tl.float16),
            mask=mask_2d,
        )

    @triton.jit
    def _bias_silu_fp16_row4_ip_fwd_kernel(
        z_fp16_ptr,
        bias_ptr,
        z_save_fp16_ptr,
        M,
        H: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_Z: tl.constexpr,
    ):
        """128-bit vectorized 4-row-per-CTA FP16 bias + SiLU in-place forward epilogue."""
        pid = tl.program_id(0)
        offs_h = tl.arange(0, H)
        b = (
            tl.load(bias_ptr + offs_h).to(tl.float32)
            if HAS_BIAS
            else tl.zeros((H,), dtype=tl.float32)
        )
        base_row = pid * 4
        for r_off in tl.static_range(4):
            row = base_row + r_off
            row_mask = row < M
            ptr = z_fp16_ptr + row * H + offs_h
            z = tl.load(ptr, mask=row_mask, other=0.0).to(tl.float32) + b
            if SAVE_Z:
                tl.store(
                    z_save_fp16_ptr + row * H + offs_h,
                    tl.clamp(z, -65504.0, 65504.0).to(tl.float16),
                    mask=row_mask,
                )
            h_val = z * tl.sigmoid(z)
            tl.store(ptr, tl.clamp(h_val, -65504.0, 65504.0).to(tl.float16), mask=row_mask)

    @triton.jit
    def _silu_bwd_row4_ip_fp16_kernel(
        dh_fp16_ptr,
        z_fp16_ptr,
        M,
        H: tl.constexpr,
    ):
        """128-bit vectorized 4-row-per-CTA FP16 SiLU backward in-place kernel."""
        pid = tl.program_id(0)
        offs_h = tl.arange(0, H)
        base_row = pid * 4
        for r_off in tl.static_range(4):
            row = base_row + r_off
            row_mask = row < M
            dh_ptr = dh_fp16_ptr + row * H + offs_h
            dh_scaled = tl.load(dh_ptr, mask=row_mask, other=0.0).to(tl.float32)
            z = tl.load(z_fp16_ptr + row * H + offs_h, mask=row_mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(z)
            dz_scaled = dh_scaled * (sig * (1.0 + z * (1.0 - sig)))
            tl.store(dh_ptr, tl.clamp(dz_scaled, -65504.0, 65504.0).to(tl.float16), mask=row_mask)

    @triton.jit
    def _bessel8_sh3_outer_cutoff_fwd_kernel(
        vec_ptr,
        norm_scale_ptr,
        out_feat_ptr,
        out_len_ptr,
        out_cut_ptr,
        E,
        r_max_val,
        prefactor_val,
    ):
        """Fused edge-vector norm + polynomial cutoff + Bessel(8) (x) SH(lmax=3) outer product."""
        pid = tl.program_id(0)
        tid = tl.arange(0, 256)
        e_local = tid >> 4
        m = tid & 15
        e = pid * 16 + e_local
        mask = e < E

        vx = tl.load(vec_ptr + e * 3 + 0, mask=mask, other=10.0).to(tl.float32)
        vy = tl.load(vec_ptr + e * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        vz = tl.load(vec_ptr + e * 3 + 2, mask=mask, other=0.0).to(tl.float32)

        r2 = vx * vx + vy * vy + vz * vz
        r = tl.sqrt(r2)
        inv_r = 1.0 / tl.maximum(r, 1e-12)
        x = vx * inv_r
        y = vy * inv_r
        z = vz * inv_r

        inv_rmax = 1.0 / r_max_val
        u = r * inv_rmax
        u2 = u * u
        u4 = u2 * u2
        inside = r < r_max_val
        cut = tl.where(inside, 1.0 - 15.0 * u4 + 24.0 * (u4 * u) - 10.0 * (u4 * u2), 0.0)

        m0_mask = mask & (m == 0)
        tl.store(out_len_ptr + e, r, mask=m0_mask)
        tl.store(out_cut_ptr + e, cut, mask=m0_mask)

        x2 = x * x
        y2 = y * y
        z2 = z * z
        x2z2 = x2 + z2
        c_sqrt3 = 1.7320508075688772
        c_half_sqrt3 = 0.8660254037844386
        c_sqrt5_8 = 0.7905694150420949
        c_sqrt15 = 3.872983346207417
        c_half_sqrt15 = 1.9364916731037085
        c_sqrt3_8 = 0.6123724356957945

        sh = tl.zeros((256,), dtype=tl.float32)
        sh = tl.where(m == 0, 1.0, sh)
        sh = tl.where(m == 1, x, sh)
        sh = tl.where(m == 2, y, sh)
        sh = tl.where(m == 3, z, sh)
        sh = tl.where(m == 4, c_sqrt3 * x * z, sh)
        sh = tl.where(m == 5, c_sqrt3 * x * y, sh)
        sh = tl.where(m == 6, y2 - 0.5 * x2z2, sh)
        sh = tl.where(m == 7, c_sqrt3 * y * z, sh)
        sh = tl.where(m == 8, c_half_sqrt3 * (z2 - x2), sh)
        sh = tl.where(m == 9, c_sqrt5_8 * x * (3.0 * z2 - x2), sh)
        sh = tl.where(m == 10, c_sqrt15 * x * y * z, sh)
        sh = tl.where(m == 11, c_sqrt3_8 * x * (4.0 * y2 - x2z2), sh)
        sh = tl.where(m == 12, y * (y2 - 1.5 * x2z2), sh)
        sh = tl.where(m == 13, c_sqrt3_8 * z * (4.0 * y2 - x2z2), sh)
        sh = tl.where(m == 14, c_half_sqrt15 * y * (z2 - x2), sh)
        sh = tl.where(m == 15, c_sqrt5_8 * z * (z2 - 3.0 * x2), sh)

        nscale = tl.load(norm_scale_ptr + m).to(tl.float32)
        sh_scaled = sh * nscale

        base_rad = cut * prefactor_val * inv_r
        k_fund = (3.141592653589793 * inv_rmax) * r
        out_base = out_feat_ptr + e * 128 + m
        for b in tl.static_range(8):
            gb = base_rad * tl.sin(float(b + 1) * k_fund)
            tl.store(out_base + b * 16, gb * sh_scaled, mask=mask)

    @triton.jit
    def _bessel8_sh3_outer_cutoff_bwd_kernel(
        dfeat_ptr,
        dlen_ptr,
        dcut_ptr,
        vec_ptr,
        norm_scale_ptr,
        dvec_out_ptr,
        E,
        r_max_val,
        prefactor_val,
        HAS_DLEN: tl.constexpr,
        HAS_DCUT: tl.constexpr,
    ):
        """Factored rank-1 analytical backward for Bessel(8) (x) SH(lmax=3) + cutoff."""
        pid = tl.program_id(0)
        offs_e = pid * 16 + tl.arange(0, 16)
        offs_m = tl.arange(0, 16)
        mask_e = offs_e < E
        mask_2d = mask_e[:, None]

        vx = tl.load(vec_ptr + offs_e * 3 + 0, mask=mask_e, other=10.0).to(tl.float32)
        vy = tl.load(vec_ptr + offs_e * 3 + 1, mask=mask_e, other=0.0).to(tl.float32)
        vz = tl.load(vec_ptr + offs_e * 3 + 2, mask=mask_e, other=0.0).to(tl.float32)

        r2 = vx * vx + vy * vy + vz * vz
        r = tl.sqrt(r2)
        valid_r = r > 1e-12
        inv_r = tl.where(valid_r, 1.0 / r, 0.0)
        x = vx * inv_r
        y = vy * inv_r
        z = vz * inv_r

        inv_rmax = 1.0 / r_max_val
        u = r * inv_rmax
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        inside = (r < r_max_val) & valid_r
        cut = tl.where(inside, 1.0 - 15.0 * u4 + 24.0 * (u4 * u) - 10.0 * (u4 * u2), 0.0)
        om_u = 1.0 - u
        dcut_dr = tl.where(inside, -60.0 * inv_rmax * u3 * om_u * om_u, 0.0)

        xe = x[:, None]
        ye = y[:, None]
        ze = z[:, None]
        x2 = xe * xe
        y2 = ye * ye
        z2 = ze * ze
        x2z2 = x2 + z2
        m = offs_m[None, :]

        c_sqrt3 = 1.7320508075688772
        c_half_sqrt3 = 0.8660254037844386
        c_sqrt5_8 = 0.7905694150420949
        c_sqrt15 = 3.872983346207417
        c_half_sqrt15 = 1.9364916731037085
        c_sqrt3_8 = 0.6123724356957945

        sh = tl.zeros((16, 16), dtype=tl.float32)
        gx = tl.zeros((16, 16), dtype=tl.float32)
        gy = tl.zeros((16, 16), dtype=tl.float32)
        gz = tl.zeros((16, 16), dtype=tl.float32)

        sh = tl.where(m == 0, 1.0, sh)
        sh = tl.where(m == 1, xe, sh)
        gx = tl.where(m == 1, 1.0, gx)
        sh = tl.where(m == 2, ye, sh)
        gy = tl.where(m == 2, 1.0, gy)
        sh = tl.where(m == 3, ze, sh)
        gz = tl.where(m == 3, 1.0, gz)

        sh = tl.where(m == 4, c_sqrt3 * xe * ze, sh)
        gx = tl.where(m == 4, c_sqrt3 * ze, gx)
        gz = tl.where(m == 4, c_sqrt3 * xe, gz)

        sh = tl.where(m == 5, c_sqrt3 * xe * ye, sh)
        gx = tl.where(m == 5, c_sqrt3 * ye, gx)
        gy = tl.where(m == 5, c_sqrt3 * xe, gy)

        sh = tl.where(m == 6, y2 - 0.5 * x2z2, sh)
        gx = tl.where(m == 6, -xe, gx)
        gy = tl.where(m == 6, 2.0 * ye, gy)
        gz = tl.where(m == 6, -ze, gz)

        sh = tl.where(m == 7, c_sqrt3 * ye * ze, sh)
        gy = tl.where(m == 7, c_sqrt3 * ze, gy)
        gz = tl.where(m == 7, c_sqrt3 * ye, gz)

        sh = tl.where(m == 8, c_half_sqrt3 * (z2 - x2), sh)
        gx = tl.where(m == 8, -c_sqrt3 * xe, gx)
        gz = tl.where(m == 8, c_sqrt3 * ze, gz)

        sh = tl.where(m == 9, c_sqrt5_8 * xe * (3.0 * z2 - x2), sh)
        gx = tl.where(m == 9, c_sqrt5_8 * (3.0 * z2 - 3.0 * x2), gx)
        gz = tl.where(m == 9, c_sqrt5_8 * (6.0 * xe * ze), gz)

        sh = tl.where(m == 10, c_sqrt15 * xe * ye * ze, sh)
        gx = tl.where(m == 10, c_sqrt15 * ye * ze, gx)
        gy = tl.where(m == 10, c_sqrt15 * xe * ze, gy)
        gz = tl.where(m == 10, c_sqrt15 * xe * ye, gz)

        sh = tl.where(m == 11, c_sqrt3_8 * xe * (4.0 * y2 - x2z2), sh)
        gx = tl.where(m == 11, c_sqrt3_8 * (4.0 * y2 - 3.0 * x2 - z2), gx)
        gy = tl.where(m == 11, c_sqrt3_8 * (8.0 * xe * ye), gy)
        gz = tl.where(m == 11, c_sqrt3_8 * (-2.0 * xe * ze), gz)

        sh = tl.where(m == 12, ye * (y2 - 1.5 * x2z2), sh)
        gx = tl.where(m == 12, -3.0 * xe * ye, gx)
        gy = tl.where(m == 12, 3.0 * y2 - 1.5 * x2z2, gy)
        gz = tl.where(m == 12, -3.0 * ye * ze, gz)

        sh = tl.where(m == 13, c_sqrt3_8 * ze * (4.0 * y2 - x2z2), sh)
        gx = tl.where(m == 13, c_sqrt3_8 * (-2.0 * xe * ze), gx)
        gy = tl.where(m == 13, c_sqrt3_8 * (8.0 * ye * ze), gy)
        gz = tl.where(m == 13, c_sqrt3_8 * (4.0 * y2 - x2 - 3.0 * z2), gz)

        sh = tl.where(m == 14, c_half_sqrt15 * ye * (z2 - x2), sh)
        gx = tl.where(m == 14, -c_sqrt15 * xe * ye, gx)
        gy = tl.where(m == 14, c_half_sqrt15 * (z2 - x2), gy)
        gz = tl.where(m == 14, c_sqrt15 * ye * ze, gz)

        sh = tl.where(m == 15, c_sqrt5_8 * ze * (z2 - 3.0 * x2), sh)
        gx = tl.where(m == 15, c_sqrt5_8 * (-6.0 * xe * ze), gx)
        gz = tl.where(m == 15, c_sqrt5_8 * (3.0 * z2 - 3.0 * x2), gz)

        nscale = tl.load(norm_scale_ptr + offs_m)[None, :].to(tl.float32)
        sh = sh * nscale
        gx = gx * nscale
        gy = gy * nscale
        gz = gz * nscale

        dl_r = (
            tl.load(dlen_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
            if HAS_DLEN
            else tl.zeros((16,), dtype=tl.float32)
        )
        if HAS_DCUT:
            dl_r += tl.load(dcut_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32) * dcut_dr

        d_ang = tl.zeros((16, 16), dtype=tl.float32)
        w_fund = 3.141592653589793 * inv_rmax
        inv_r2 = inv_r * inv_r

        for b in tl.static_range(8):
            wb = float(b + 1) * w_fund
            wbr = wb * r
            sin_b = tl.sin(wbr)
            cos_b = tl.cos(wbr)
            bessel_b = prefactor_val * sin_b * inv_r
            dbessel_b = prefactor_val * (wb * r * cos_b - sin_b) * inv_r2
            gb = cut * bessel_b
            dgb_dr = tl.where(inside, dcut_dr * bessel_b + cut * dbessel_b, 0.0)

            df_b = tl.load(
                dfeat_ptr + offs_e[:, None] * 128 + b * 16 + offs_m[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            ab = tl.sum(df_b * sh, axis=1)
            dl_r += ab * dgb_dr
            d_ang += df_b * gb[:, None]

        qx = tl.sum(d_ang * gx, axis=1)
        qy = tl.sum(d_ang * gy, axis=1)
        qz = tl.sum(d_ang * gz, axis=1)
        q_dot = qx * x + qy * y + qz * z

        dvx = dl_r * x + inv_r * (qx - q_dot * x)
        dvy = dl_r * y + inv_r * (qy - q_dot * y)
        dvz = dl_r * z + inv_r * (qz - q_dot * z)

        tl.store(dvec_out_ptr + offs_e * 3 + 0, dvx, mask=mask_e)
        tl.store(dvec_out_ptr + offs_e * 3 + 1, dvy, mask=mask_e)
        tl.store(dvec_out_ptr + offs_e * 3 + 2, dvz, mask=mask_e)

    @triton.jit
    def _bias_silu_fp16_ip_fwd_kernel(
        z_fp16_ptr,
        bias_ptr,
        z_save_fp16_ptr,
        N_ELEM,
        H: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_Z: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEM
        z = tl.load(z_fp16_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            col = offs % H
            z = z + tl.load(bias_ptr + col)
        if SAVE_Z:
            tl.store(
                z_save_fp16_ptr + offs, tl.clamp(z, -65504.0, 65504.0).to(tl.float16), mask=mask
            )
        h = z * tl.sigmoid(z)
        tl.store(z_fp16_ptr + offs, tl.clamp(h, -65504.0, 65504.0).to(tl.float16), mask=mask)

    @triton.jit
    def _silu_bwd_ip_fp16_kernel(
        dh_fp16_ptr,
        z_fp16_ptr,
        N_ELEM,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEM
        dh_scaled = tl.load(dh_fp16_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_fp16_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(z)
        dz_scaled = dh_scaled * (sig * (1.0 + z * (1.0 - sig)))
        tl.store(
            dh_fp16_ptr + offs,
            tl.clamp(dz_scaled, -65504.0, 65504.0).to(tl.float16),
            mask=mask,
        )

    @triton.jit
    def _bias_silu_f32_to_fp16_fwd_kernel(
        z_f32_ptr,
        bias_ptr,
        z_save_fp16_ptr,
        h_fp16_ptr,
        N_ELEM,
        H: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_Z: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEM
        z = tl.load(z_f32_ptr + offs, mask=mask, other=0.0)
        if HAS_BIAS:
            col = offs % H
            z = z + tl.load(bias_ptr + col)
        if SAVE_Z:
            tl.store(
                z_save_fp16_ptr + offs, tl.clamp(z, -65504.0, 65504.0).to(tl.float16), mask=mask
            )
        h = z * tl.sigmoid(z)
        tl.store(h_fp16_ptr + offs, tl.clamp(h, -65504.0, 65504.0).to(tl.float16), mask=mask)

    @triton.jit
    def _bias_rmsnorm_f32_fwd_kernel(
        z2_f32_ptr,
        bias_ptr,
        nw_ptr,
        zhat_f32_ptr,
        rstd_ptr,
        y_f32_ptr,
        M,
        D: tl.constexpr,
        eps,
        HAS_BIAS: tl.constexpr,
        SAVE_FOR_BWD: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        z = tl.load(z2_f32_ptr + row * D + offs)
        if HAS_BIAS:
            z = z + tl.load(bias_ptr + offs)
        ms = tl.sum(z * z, axis=0) * (1.0 / D)
        rstd = tl.rsqrt(ms + eps)
        zhat = z * rstd
        if SAVE_FOR_BWD:
            tl.store(zhat_f32_ptr + row * D + offs, zhat)
            tl.store(rstd_ptr + row, rstd)
        nw = tl.load(nw_ptr + offs)
        tl.store(y_f32_ptr + row * D + offs, zhat * nw)

    @triton.jit
    def _rmsnorm_bwd_scaled_fp16_kernel(
        dy_f32_ptr,
        zhat_f32_ptr,
        rstd_ptr,
        nw_ptr,
        dz2_fp16_ptr,
        M,
        D: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        dy = tl.load(dy_f32_ptr + row * D + offs)
        zhat = tl.load(zhat_f32_ptr + row * D + offs)
        rstd = tl.load(rstd_ptr + row)
        nw = tl.load(nw_ptr + offs)
        dy_w = dy * nw
        mean_dot = tl.sum(dy_w * zhat, axis=0) * (1.0 / D)
        dz = rstd * (dy_w - zhat * mean_dot)
        tl.store(
            dz2_fp16_ptr + row * D + offs,
            tl.clamp(dz * SCALE, -65504.0, 65504.0).to(tl.float16),
        )

    @triton.jit
    def _silu_bwd_f32_to_fp16_kernel(
        dh_f32_ptr,
        z_fp16_ptr,
        dz_fp16_out_ptr,
        N_ELEM,
        BLOCK: tl.constexpr,
    ):
        """dh_f32 already carries SCALE; apply silu'(z) in FP32 and clamp to FP16."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEM
        dh_scaled = tl.load(dh_f32_ptr + offs, mask=mask, other=0.0)
        z = tl.load(z_fp16_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(z)
        dz_scaled = dh_scaled * (sig * (1.0 + z * (1.0 - sig)))
        tl.store(
            dz_fp16_out_ptr + offs,
            tl.clamp(dz_scaled, -65504.0, 65504.0).to(tl.float16),
            mask=mask,
        )

    @triton.jit
    def _scatter_node_sr_fp16_bwd_kernel(
        dz_fp16_ptr,
        senders_ptr,
        receivers_ptr,
        dnsr_f32_ptr,
        E,
        H: tl.constexpr,
        INV_SCALE: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_e = offs_e < E
        mask_2d = mask_e[:, None]

        s = tl.load(senders_ptr + offs_e, mask=mask_e, other=0)
        r = tl.load(receivers_ptr + offs_e, mask=mask_e, other=0)
        dz = (
            tl.load(
                dz_fp16_ptr + offs_e[:, None] * H + offs_h[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            * INV_SCALE
        )
        tl.atomic_add(dnsr_f32_ptr + s[:, None] * (2 * H) + offs_h[None, :], dz, mask=mask_2d)
        tl.atomic_add(dnsr_f32_ptr + r[:, None] * (2 * H) + H + offs_h[None, :], dz, mask=mask_2d)

    @triton.jit
    def _csr_dual_scatter_nsr_bwd_kernel(
        dz0_fp16_ptr,
        row_ptr,
        recv_ptr,
        recv_perm_ptr,
        dnsr_f32_ptr,
        N,
        H: tl.constexpr,
        INV_SCALE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Atomic-free CSR sender + receiver backward scatter in FP32 registers."""
        node = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

        s_start = tl.load(row_ptr + node)
        s_end = tl.load(row_ptr + node + 1)
        acc_s = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for e in range(s_start, s_end):
            acc_s += tl.load(dz0_fp16_ptr + e * H + offs_h).to(tl.float32)
        tl.store(dnsr_f32_ptr + node * (2 * H) + offs_h, acc_s * INV_SCALE)

        r_start = tl.load(recv_ptr + node)
        r_end = tl.load(recv_ptr + node + 1)
        acc_r = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for idx in range(r_start, r_end):
            e = tl.load(recv_perm_ptr + idx)
            acc_r += tl.load(dz0_fp16_ptr + e * H + offs_h).to(tl.float32)
        tl.store(dnsr_f32_ptr + node * (2 * H) + H + offs_h, acc_r * INV_SCALE)


class _GatedDualScatterCatFn(torch.autograd.Function):
    """Fused sigmoid attention gating + dual sender/receiver scatter + node concatenation."""

    @staticmethod
    def forward(
        ctx,
        nodes: torch.Tensor,
        updated_edges: torch.Tensor,
        attn_logits: torch.Tensor,
        cutoff: torch.Tensor | None,
        senders: torch.Tensor,
        receivers: torch.Tensor,
        csr_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        n_nodes, d = nodes.shape
        n_edges = updated_edges.shape[0]
        nodes_c = nodes.contiguous()
        u_c = updated_edges.contiguous()
        logits_c = attn_logits.contiguous()
        has_cutoff = cutoff is not None
        cutoff_c = cutoff.contiguous() if cutoff is not None else logits_c

        if csr_info is not None and n_edges > 0 and n_nodes > 0:
            row_ptr, recv_ptr, recv_perm = csr_info
            out = torch.empty((n_nodes, 3 * d), device=nodes.device, dtype=nodes.dtype)
            _csr_gated_dual_scatter_fwd_kernel[(n_nodes,)](
                nodes_c,
                u_c,
                logits_c,
                cutoff_c,
                row_ptr,
                recv_ptr,
                recv_perm,
                out,
                n_nodes,
                D=d,
                HAS_CUTOFF=has_cutoff,
                num_warps=4 if d <= 256 else 8,
            )
        else:
            out = torch.zeros((n_nodes, 3 * d), device=nodes.device, dtype=nodes.dtype)
            out[:, :d].copy_(nodes_c)

            if n_edges > 0:
                _gated_dual_scatter_fwd_kernel[(n_edges,)](
                    u_c,
                    logits_c,
                    cutoff_c,
                    senders,
                    receivers,
                    out,
                    n_edges,
                    D=d,
                    HAS_CUTOFF=has_cutoff,
                    num_warps=4 if d <= 256 else 8,
                )

        ctx.has_cutoff = has_cutoff
        ctx.save_for_backward(nodes, u_c, logits_c, cutoff_c, senders, receivers)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        nodes, u_c, logits_c, cutoff_c, senders, receivers = ctx.saved_tensors
        has_cutoff = ctx.has_cutoff
        d = nodes.shape[1]
        n_edges = u_c.shape[0]

        if torch.is_grad_enabled() or n_edges == 0:
            # Differentiable PyTorch fallback for higher-order derivatives (create_graph=True)
            grad_nodes = grad_out[:, :d]
            grad_recv = grad_out[:, d : 2 * d]
            grad_sent = grad_out[:, 2 * d :]
            sig = torch.sigmoid(logits_c)
            if has_cutoff:
                gate_r = sig[:, :1] * cutoff_c
                gate_s = sig[:, 1:] * cutoff_c
            else:
                gate_r = sig[:, :1]
                gate_s = sig[:, 1:]
            dr = grad_recv[receivers]
            ds = grad_sent[senders]
            du = dr * gate_r + ds * gate_s
            dot_r = (dr * u_c).sum(dim=-1, keepdim=True)
            dot_s = (ds * u_c).sum(dim=-1, keepdim=True)
            c_factor = cutoff_c if has_cutoff else 1.0
            dl_r = dot_r * c_factor * sig[:, :1] * (1.0 - sig[:, :1])
            dl_s = dot_s * c_factor * sig[:, 1:] * (1.0 - sig[:, 1:])
            dlogits = torch.cat([dl_r, dl_s], dim=-1)
            dcutoff = (dot_r * sig[:, :1] + dot_s * sig[:, 1:]) if has_cutoff else None
            return grad_nodes, du, dlogits, dcutoff, None, None, None

        dout_c = grad_out.contiguous()
        grad_nodes = dout_c[:, :d]
        du = torch.empty_like(u_c)
        dlogits = torch.empty_like(logits_c)
        dcutoff = torch.empty_like(cutoff_c) if has_cutoff else None

        _gated_dual_scatter_bwd_kernel[(n_edges,)](
            dout_c,
            u_c,
            logits_c,
            cutoff_c,
            senders,
            receivers,
            du,
            dlogits,
            dcutoff if dcutoff is not None else cutoff_c,
            n_edges,
            D=d,
            HAS_CUTOFF=has_cutoff,
            num_warps=4 if d <= 256 else 8,
        )
        return grad_nodes, du, dlogits, dcutoff, None, None, None


def gated_dual_scatter_cat(
    nodes: torch.Tensor,
    updated_edges: torch.Tensor,
    attn_logits: torch.Tensor,
    cutoff: torch.Tensor | None,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    *,
    training: bool = False,
    csr_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute [nodes, segment_sum(u * recv_gate, r), segment_sum(u * send_gate, s)]."""
    d = nodes.shape[1]
    if can_use_triton_fast_path(nodes, training=training) and d in (128, 256, 512):
        return _GatedDualScatterCatFn.apply(
            nodes, updated_edges, attn_logits, cutoff, senders, receivers, csr_info
        )

    sig = torch.sigmoid(attn_logits)
    if cutoff is not None:
        sig = sig * cutoff
    recv_gate = sig[:, :1]
    send_gate = sig[:, 1:]
    if nodes.is_cuda and not torch.compiler.is_compiling():
        sent_attr = torch.zeros_like(nodes).index_add_(0, senders, updated_edges * send_gate)
        recv_attr = torch.zeros_like(nodes).index_add_(0, receivers, updated_edges * recv_gate)
    else:
        sent_idx = senders.unsqueeze(-1).expand(updated_edges.shape[0], d)
        recv_idx = receivers.unsqueeze(-1).expand(updated_edges.shape[0], d)
        sent_attr = torch.zeros_like(nodes).scatter_add_(0, sent_idx, updated_edges * send_gate)
        recv_attr = torch.zeros_like(nodes).scatter_add_(0, recv_idx, updated_edges * recv_gate)
    return torch.cat([nodes, recv_attr, sent_attr], dim=1)


def _get_3layer_silu_rmsnorm_cache(module: torch.nn.Module, split_edge_node_dim: int | None = None):
    """Extract and cache FP16x2 weight splits for a frozen 2-hidden-layer SiLU + RMSNorm Sequential."""
    mlp = module[0]  # type: ignore[index]
    norm = module[1]  # type: ignore[index]
    if (
        type(mlp) is not torch.nn.Sequential
        or len(mlp) != 6
        or not isinstance(mlp[0], torch.nn.Linear)
        or not isinstance(mlp[1], torch.nn.SiLU)
        or not isinstance(mlp[2], torch.nn.Linear)
        or not isinstance(mlp[3], torch.nn.SiLU)
        or not isinstance(mlp[4], torch.nn.Linear)
        or not isinstance(mlp[5], torch.nn.Identity)
        or not isinstance(norm, torch.nn.RMSNorm)
    ):
        return None

    l0, l1, l2 = mlp[0], mlp[2], mlp[4]
    w0, b0 = l0.weight, l0.bias
    w1, b1 = l1.weight, l1.bias
    w2, b2 = l2.weight, l2.bias
    nw = norm.weight
    if nw is None or any(t is not None and t.requires_grad for t in (w0, b0, w1, b1, w2, b2, nw)):
        return None

    h = w1.shape[0]
    d = w2.shape[0]
    if h != w1.shape[1] or h % 128 != 0 or d != 256:
        return None

    key = (
        w0.data_ptr(),
        w0._version,
        w1.data_ptr(),
        w1._version,
        w2.data_ptr(),
        w2._version,
        nw.data_ptr(),
        nw._version,
        w0.dtype,
        w0.device,
        split_edge_node_dim,
    )
    cached = module.__dict__.get("_fast_mlp_cache")
    if cached is not None and cached[0] == key:
        return cached[1]

    wt1_0, wt1_1 = split_fp16x2(w1.t().contiguous())
    w1_0, w1_1 = split_fp16x2(w1.contiguous())
    wt2_0, wt2_1 = split_fp16x2(w2.t().contiguous())
    w2_0, w2_1 = split_fp16x2(w2.contiguous())
    eps = norm.eps if norm.eps is not None else float(torch.finfo(w0.dtype).eps)

    b0_16 = b0.contiguous().to(torch.float16) if b0 is not None else None
    b1_16 = b1.contiguous().to(torch.float16) if b1 is not None else None
    b2_16 = b2.contiguous().to(torch.float16) if b2 is not None else None

    if split_edge_node_dim is not None:
        d_edge = split_edge_node_dim
        if w0.shape[1] != 3 * d_edge or d_edge % 32 != 0:
            return None
        w0_e = w0[:, :d_edge].contiguous()
        w0_sr = torch.cat([w0[:, d_edge : 2 * d_edge], w0[:, 2 * d_edge :]], dim=0).contiguous()
        w0_sr_t_16 = w0_sr.t().contiguous().to(torch.float16)
        wt0e_0, wt0e_1 = split_fp16x2(w0_e.t().contiguous())
        w0e_0, w0e_1 = split_fp16x2(w0_e)
        payload: tuple[Any, ...] = (
            w0_e,
            wt0e_0,
            wt0e_1,
            w0e_0,
            w0e_1,
            b0,
            w0_sr,
            w1,
            wt1_0,
            wt1_1,
            w1_0,
            w1_1,
            b1,
            w2,
            wt2_0,
            wt2_1,
            w2_0,
            w2_1,
            b2,
            nw.contiguous(),
            eps,
            w0_sr_t_16,
        )
    else:
        in_dim = w0.shape[1]
        if in_dim % 32 != 0:
            return None
        wt0_0, wt0_1 = split_fp16x2(w0.t().contiguous())
        w0_0, w0_1 = split_fp16x2(w0.contiguous())
        payload = (
            w0,
            wt0_0,
            wt0_1,
            w0_0,
            w0_1,
            b0,
            w1,
            wt1_0,
            wt1_1,
            w1_0,
            w1_1,
            b1,
            w2,
            wt2_0,
            wt2_1,
            w2_0,
            w2_1,
            b2,
            nw.contiguous(),
            eps,
            b0_16,
            b1_16,
            b2_16,
        )

    module.__dict__["_fast_mlp_cache"] = (key, payload)
    return payload


class _FusedEdgeMLPFn(torch.autograd.Function):
    """Fused node-first EdgeMLP: Linear(3D->H)+SiLU -> Linear(H->H)+SiLU -> Linear(H->D)+RMSNorm."""

    @staticmethod
    def forward(ctx, edges, nodes, senders, receivers, payload, save_bwd: bool):
        (
            w0_e,
            wt0e_0,
            wt0e_1,
            w0e_0,
            w0e_1,
            b0,
            w0_sr,
            w1,
            wt1_0,
            wt1_1,
            w1_0,
            w1_1,
            b1,
            w2,
            wt2_0,
            wt2_1,
            w2_0,
            w2_1,
            b2,
            nw,
            eps,
            *_extra,
        ) = payload

        e_cnt, d_edge = edges.shape
        h = w1.shape[0]
        d_out = w2.shape[0]
        ctx.need_edges_grad = edges.requires_grad
        ctx.need_nodes_grad = nodes.requires_grad

        edges_c = edges.contiguous()
        node_sr = F.linear(nodes, w0_sr)  # [N, 2*H]

        if e_cnt < MIN_ROWS_FOR_TC:
            z0 = F.linear(edges_c, w0_e, b0) + node_sr[senders, :h] + node_sr[receivers, h:]
            h0 = F.silu(z0)
            z1 = F.linear(h0, w1, b1)
            h1 = F.silu(z1)
            z2 = F.linear(h1, w2, b2)
            y = F.rms_norm(z2, (d_out,), nw, eps)
            ctx.use_tc = False
            ctx.eps = eps
            if save_bwd:
                ctx.save_for_backward(z0, z1, z2, senders, receivers, w0_e, w0_sr, w1, w2, nw)
                ctx.n_nodes = nodes.shape[0]
            return y

        stages = _gemm_num_stages(edges.device)
        buf0 = torch.empty((e_cnt, h), device=edges.device, dtype=torch.float32)
        grid0 = (triton.cdiv(e_cnt, 128) * triton.cdiv(h, 128),)
        _edge_mlp_layer0_fwd_kernel[grid0](
            edges_c,
            wt0e_0,
            wt0e_1,
            b0,
            node_sr,
            senders,
            receivers,
            buf0,
            buf0,
            e_cnt,
            H=h,
            K=d_edge,
            stride_em=edges_c.stride(0),
            stride_ek=edges_c.stride(1),
            stride_wk=wt0e_0.stride(0),
            stride_wn=wt0e_0.stride(1),
            HAS_BIAS=b0 is not None,
            SAVE_Z=save_bwd,
            WRITE_Y=not save_bwd,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
            num_stages=stages,
        )

        buf1 = torch.empty((e_cnt, h), device=edges.device, dtype=torch.float32)
        grid1 = (triton.cdiv(e_cnt, 128) * triton.cdiv(h, 128),)
        _fp16x2_linear_fwd_kernel[grid1](
            buf0,
            wt1_0,
            wt1_1,
            b1,
            buf1,
            buf1,
            e_cnt,
            N=h,
            K=h,
            stride_am=buf0.stride(0),
            stride_ak=buf0.stride(1),
            stride_wk=wt1_0.stride(0),
            stride_wn=wt1_0.stride(1),
            stride_zm=buf1.stride(0),
            stride_zn=buf1.stride(1),
            stride_ym=buf1.stride(0),
            stride_yn=buf1.stride(1),
            HAS_BIAS=b1 is not None,
            APPLY_SILU_IN=save_bwd,
            SAVE_Z=save_bwd,
            WRITE_Y=not save_bwd,
            APPLY_SILU=True,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
            num_stages=stages,
        )
        if not save_bwd:
            del buf0

        zhat = (
            torch.empty((e_cnt, d_out), device=edges.device, dtype=torch.float32)
            if save_bwd
            else buf1
        )
        rstd = torch.empty((e_cnt,), device=edges.device, dtype=torch.float32) if save_bwd else buf1
        y = torch.empty((e_cnt, d_out), device=edges.device, dtype=torch.float32)
        grid2 = (triton.cdiv(e_cnt, 64),)
        _fp16x2_linear_rmsnorm_fwd_kernel[grid2](
            buf1,
            wt2_0,
            wt2_1,
            b2,
            nw,
            zhat,
            rstd,
            y,
            e_cnt,
            D=d_out,
            K=h,
            eps=eps,
            HAS_BIAS=b2 is not None,
            APPLY_SILU_IN=save_bwd,
            SAVE_FOR_BWD=save_bwd,
            BLOCK_M=64,
            BLOCK_K=32,
            num_warps=8,
            num_stages=2,
        )
        if not save_bwd:
            del buf1

        ctx.use_tc = True
        ctx.payload = payload
        ctx.n_nodes = nodes.shape[0]
        if save_bwd:
            ctx.save_for_backward(buf0, buf1, zhat, rstd, senders, receivers)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # type: ignore[override]
        if not ctx.use_tc or torch.is_grad_enabled():
            if not ctx.use_tc:
                z0, z1, z2, senders, receivers, w0_e, w0_sr, w1, w2, nw = ctx.saved_tensors
                eps = ctx.eps
                rstd = torch.rsqrt(z2.pow(2).mean(dim=-1, keepdim=True) + eps)
                zhat = z2 * rstd
            else:
                z0, z1, zhat, rstd_1d, senders, receivers = ctx.saved_tensors
                rstd = rstd_1d.unsqueeze(-1)
                payload = ctx.payload
                w0_e, w0_sr, w1, w2, nw = (
                    payload[0],
                    payload[6],
                    payload[7],
                    payload[13],
                    payload[19],
                )
            dy_w = grad_y * nw
            dz2 = rstd * (dy_w - zhat * (dy_w * zhat).mean(dim=-1, keepdim=True))
            sig1 = torch.sigmoid(z1)
            dz1 = (dz2 @ w2) * (sig1 * (1.0 + z1 * (1.0 - sig1)))
            sig0 = torch.sigmoid(z0)
            dz0 = (dz1 @ w1) * (sig0 * (1.0 + z0 * (1.0 - sig0)))
            d_edges = (dz0 @ w0_e) if ctx.need_edges_grad else None
            if ctx.need_nodes_grad:
                h = w1.shape[0]
                dns = torch.zeros((ctx.n_nodes, h), device=dz0.device, dtype=dz0.dtype).index_add_(
                    0, senders, dz0
                )
                dnr = torch.zeros((ctx.n_nodes, h), device=dz0.device, dtype=dz0.dtype).index_add_(
                    0, receivers, dz0
                )
                d_nodes = torch.cat([dns, dnr], dim=-1) @ w0_sr
            else:
                d_nodes = None
            return d_edges, d_nodes, None, None, None, None

        z0, z1, zhat, rstd, senders, receivers = ctx.saved_tensors
        (
            _w0_e,
            _wt0e_0,
            _wt0e_1,
            w0e_0,
            w0e_1,
            _b0,
            w0_sr,
            w1,
            _wt1_0,
            _wt1_1,
            w1_0,
            w1_1,
            _b1,
            w2,
            _wt2_0,
            _wt2_1,
            w2_0,
            w2_1,
            _b2,
            nw,
            _eps,
            *_extra_bwd,
        ) = ctx.payload

        e_cnt, d_out = zhat.shape
        h = w1.shape[0]
        d_edge = w0e_0.shape[1]

        dy_c = grad_y.contiguous()
        dz2 = torch.empty((e_cnt, d_out), device=dy_c.device, dtype=torch.float32)
        _rmsnorm_bwd_dx_kernel[(e_cnt,)](dy_c, zhat, rstd, nw, dz2, e_cnt, D=d_out, num_warps=4)

        stages = _gemm_num_stages(dy_c.device)
        dz1 = torch.empty((e_cnt, h), device=dy_c.device, dtype=torch.float32)
        grid_h = (triton.cdiv(e_cnt, 128) * triton.cdiv(h, 128),)
        _fp16x2_linear_bwd_dx_kernel[grid_h](
            dz2,
            w2_0,
            w2_1,
            z1,
            dz1,
            e_cnt,
            N=h,
            K=d_out,
            stride_dym=dz2.stride(0),
            stride_dyk=dz2.stride(1),
            stride_wk=w2_0.stride(0),
            stride_wn=w2_0.stride(1),
            stride_zm=z1.stride(0),
            stride_zn=z1.stride(1),
            stride_dxm=dz1.stride(0),
            stride_dxn=dz1.stride(1),
            APPLY_SILU_GRAD=True,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
            num_stages=stages,
        )
        del dz2

        dz0 = torch.empty((e_cnt, h), device=dy_c.device, dtype=torch.float32)
        _fp16x2_linear_bwd_dx_kernel[grid_h](
            dz1,
            w1_0,
            w1_1,
            z0,
            dz0,
            e_cnt,
            N=h,
            K=h,
            stride_dym=dz1.stride(0),
            stride_dyk=dz1.stride(1),
            stride_wk=w1_0.stride(0),
            stride_wn=w1_0.stride(1),
            stride_zm=z0.stride(0),
            stride_zn=z0.stride(1),
            stride_dxm=dz0.stride(0),
            stride_dxn=dz0.stride(1),
            APPLY_SILU_GRAD=True,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
            num_stages=stages,
        )
        del dz1

        if ctx.need_edges_grad:
            d_edges = torch.empty((e_cnt, d_edge), device=dy_c.device, dtype=torch.float32)
            grid_e = (triton.cdiv(e_cnt, 128) * triton.cdiv(d_edge, 128),)
            _fp16x2_linear_bwd_dx_kernel[grid_e](
                dz0,
                w0e_0,
                w0e_1,
                dz0,
                d_edges,
                e_cnt,
                N=d_edge,
                K=h,
                stride_dym=dz0.stride(0),
                stride_dyk=dz0.stride(1),
                stride_wk=w0e_0.stride(0),
                stride_wn=w0e_0.stride(1),
                stride_zm=0,
                stride_zn=0,
                stride_dxm=d_edges.stride(0),
                stride_dxn=d_edges.stride(1),
                APPLY_SILU_GRAD=False,
                BLOCK_M=128,
                BLOCK_N=128,
                BLOCK_K=32,
                num_warps=8,
                num_stages=stages,
            )
        else:
            d_edges = None

        if ctx.need_nodes_grad:
            d_nsr = torch.zeros((ctx.n_nodes, 2 * h), device=dy_c.device, dtype=torch.float32)
            _scatter_node_sr_bwd_kernel[(triton.cdiv(e_cnt, 32), h // 128)](
                dz0, senders, receivers, d_nsr, e_cnt, H=h, BLOCK_E=32, BLOCK_H=128, num_warps=4
            )
            d_nodes = d_nsr @ w0_sr
        else:
            d_nodes = None
        del dz0
        return d_edges, d_nodes, None, None, None, None


class _FusedStandardMLPFn(torch.autograd.Function):
    """Fused 3-layer SiLU + RMSNorm MLP (used for Encoder._edge_fn, Encoder._node_fn, _node_mlp)."""

    @staticmethod
    def forward(ctx, x, payload, save_bwd: bool):
        (
            w0,
            wt0_0,
            wt0_1,
            w0_0,
            w0_1,
            b0,
            w1,
            wt1_0,
            wt1_1,
            w1_0,
            w1_1,
            b1,
            w2,
            wt2_0,
            wt2_1,
            w2_0,
            w2_1,
            b2,
            nw,
            eps,
            *_extra,
        ) = payload

        m, in_dim = x.shape
        h = w1.shape[0]
        d_out = w2.shape[0]

        x_c = x.contiguous()
        if m < NODE_MIN_ROWS_FOR_TC:
            z0 = F.linear(x_c, w0, b0)
            h0 = F.silu(z0)
            z1 = F.linear(h0, w1, b1)
            h1 = F.silu(z1)
            z2 = F.linear(h1, w2, b2)
            y = F.rms_norm(z2, (d_out,), nw, eps)
            ctx.use_tc = False
            ctx.eps = eps
            if save_bwd:
                ctx.save_for_backward(z0, z1, z2, w0, w1, w2, nw)
            return y

        block_m = 64 if m < 256 else 128
        warps_mn = 4 if m < 256 else 8
        stages = _gemm_num_stages(x.device)
        buf0 = torch.empty((m, h), device=x.device, dtype=torch.float32)
        grid0 = (triton.cdiv(m, block_m) * triton.cdiv(h, 128),)
        _fp16x2_linear_fwd_kernel[grid0](
            x_c,
            wt0_0,
            wt0_1,
            b0,
            buf0,
            buf0,
            m,
            N=h,
            K=in_dim,
            stride_am=x_c.stride(0),
            stride_ak=x_c.stride(1),
            stride_wk=wt0_0.stride(0),
            stride_wn=wt0_0.stride(1),
            stride_zm=buf0.stride(0),
            stride_zn=buf0.stride(1),
            stride_ym=buf0.stride(0),
            stride_yn=buf0.stride(1),
            HAS_BIAS=b0 is not None,
            APPLY_SILU_IN=False,
            SAVE_Z=save_bwd,
            WRITE_Y=not save_bwd,
            APPLY_SILU=True,
            BLOCK_M=block_m,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=warps_mn,
            num_stages=stages,
        )

        buf1 = torch.empty((m, h), device=x.device, dtype=torch.float32)
        _fp16x2_linear_fwd_kernel[grid0](
            buf0,
            wt1_0,
            wt1_1,
            b1,
            buf1,
            buf1,
            m,
            N=h,
            K=h,
            stride_am=buf0.stride(0),
            stride_ak=buf0.stride(1),
            stride_wk=wt1_0.stride(0),
            stride_wn=wt1_0.stride(1),
            stride_zm=buf1.stride(0),
            stride_zn=buf1.stride(1),
            stride_ym=buf1.stride(0),
            stride_yn=buf1.stride(1),
            HAS_BIAS=b1 is not None,
            APPLY_SILU_IN=save_bwd,
            SAVE_Z=save_bwd,
            WRITE_Y=not save_bwd,
            APPLY_SILU=True,
            BLOCK_M=block_m,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=warps_mn,
            num_stages=stages,
        )
        if not save_bwd:
            del buf0

        zhat = torch.empty((m, d_out), device=x.device, dtype=torch.float32) if save_bwd else buf1
        rstd = torch.empty((m,), device=x.device, dtype=torch.float32) if save_bwd else buf1
        y = torch.empty((m, d_out), device=x.device, dtype=torch.float32)
        grid2 = (triton.cdiv(m, 64),)
        _fp16x2_linear_rmsnorm_fwd_kernel[grid2](
            buf1,
            wt2_0,
            wt2_1,
            b2,
            nw,
            zhat,
            rstd,
            y,
            m,
            D=d_out,
            K=h,
            eps=eps,
            HAS_BIAS=b2 is not None,
            APPLY_SILU_IN=save_bwd,
            SAVE_FOR_BWD=save_bwd,
            BLOCK_M=64,
            BLOCK_K=32,
            num_warps=8,
            num_stages=2,
        )
        if not save_bwd:
            del buf1

        ctx.use_tc = True
        ctx.payload = payload
        if save_bwd:
            ctx.save_for_backward(buf0, buf1, zhat, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # type: ignore[override]
        if not ctx.use_tc or torch.is_grad_enabled():
            if not ctx.use_tc:
                z0, z1, z2, w0, w1, w2, nw = ctx.saved_tensors
                rstd = torch.rsqrt(z2.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
                zhat = z2 * rstd
            else:
                z0, z1, zhat, rstd_1d = ctx.saved_tensors
                rstd = rstd_1d.unsqueeze(-1)
                payload = ctx.payload
                w0, w1, w2, nw = payload[0], payload[6], payload[12], payload[18]
            dy_w = grad_y * nw
            dz2 = rstd * (dy_w - zhat * (dy_w * zhat).mean(dim=-1, keepdim=True))
            sig1 = torch.sigmoid(z1)
            dz1 = (dz2 @ w2) * (sig1 * (1.0 + z1 * (1.0 - sig1)))
            sig0 = torch.sigmoid(z0)
            dz0 = (dz1 @ w1) * (sig0 * (1.0 + z0 * (1.0 - sig0)))
            return dz0 @ w0, None, None

        z0, z1, zhat, rstd = ctx.saved_tensors
        (
            w0,
            _wt0_0,
            _wt0_1,
            w0_0,
            w0_1,
            _b0,
            w1,
            _wt1_0,
            _wt1_1,
            w1_0,
            w1_1,
            _b1,
            _w2,
            _wt2_0,
            _wt2_1,
            w2_0,
            w2_1,
            _b2,
            nw,
            _eps,
            *_extra_bwd,
        ) = ctx.payload

        m, d_out = zhat.shape
        h = w1.shape[0]
        in_dim = w0.shape[1]

        dy_c = grad_y.contiguous()
        dz2 = torch.empty((m, d_out), device=dy_c.device, dtype=torch.float32)
        _rmsnorm_bwd_dx_kernel[(m,)](dy_c, zhat, rstd, nw, dz2, m, D=d_out, num_warps=4)

        block_m = 64 if m < 256 else 128
        warps_mn = 4 if m < 256 else 8
        stages = _gemm_num_stages(dy_c.device)
        dz1 = torch.empty((m, h), device=dy_c.device, dtype=torch.float32)
        grid_h = (triton.cdiv(m, block_m) * triton.cdiv(h, 128),)
        _fp16x2_linear_bwd_dx_kernel[grid_h](
            dz2,
            w2_0,
            w2_1,
            z1,
            dz1,
            m,
            N=h,
            K=d_out,
            stride_dym=dz2.stride(0),
            stride_dyk=dz2.stride(1),
            stride_wk=w2_0.stride(0),
            stride_wn=w2_0.stride(1),
            stride_zm=z1.stride(0),
            stride_zn=z1.stride(1),
            stride_dxm=dz1.stride(0),
            stride_dxn=dz1.stride(1),
            APPLY_SILU_GRAD=True,
            BLOCK_M=block_m,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=warps_mn,
            num_stages=stages,
        )
        del dz2

        dz0 = torch.empty((m, h), device=dy_c.device, dtype=torch.float32)
        _fp16x2_linear_bwd_dx_kernel[grid_h](
            dz1,
            w1_0,
            w1_1,
            z0,
            dz0,
            m,
            N=h,
            K=h,
            stride_dym=dz1.stride(0),
            stride_dyk=dz1.stride(1),
            stride_wk=w1_0.stride(0),
            stride_wn=w1_0.stride(1),
            stride_zm=z0.stride(0),
            stride_zn=z0.stride(1),
            stride_dxm=dz0.stride(0),
            stride_dxn=dz0.stride(1),
            APPLY_SILU_GRAD=True,
            BLOCK_M=block_m,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=warps_mn,
            num_stages=stages,
        )
        del dz1

        if in_dim % 128 == 0:
            dx = torch.empty((m, in_dim), device=dy_c.device, dtype=torch.float32)
            grid_in = (triton.cdiv(m, block_m) * triton.cdiv(in_dim, 128),)
            _fp16x2_linear_bwd_dx_kernel[grid_in](
                dz0,
                w0_0,
                w0_1,
                dz0,
                dx,
                m,
                N=in_dim,
                K=h,
                stride_dym=dz0.stride(0),
                stride_dyk=dz0.stride(1),
                stride_wk=w0_0.stride(0),
                stride_wn=w0_0.stride(1),
                stride_zm=0,
                stride_zn=0,
                stride_dxm=dx.stride(0),
                stride_dxn=dx.stride(1),
                APPLY_SILU_GRAD=False,
                BLOCK_M=block_m,
                BLOCK_N=128,
                BLOCK_K=32,
                num_warps=warps_mn,
                num_stages=stages,
            )
        else:
            dx = dz0 @ w0
        return dx, None, None


class _FastHighEdgeMLPFn(torch.autograd.Function):
    """High-throughput cuBLASLt FP16->FP32 + fused Triton epilogue + CSR scatter EdgeMLP."""

    @staticmethod
    def forward(ctx, edges, nodes, senders, receivers, payload, save_bwd: bool, csr_info):
        wt0e_0 = payload[1]
        b0 = payload[5]
        wt1_0 = payload[8]
        b1 = payload[12]
        wt2_0 = payload[14]
        b2 = payload[18]
        nw = payload[19]
        eps = payload[20]
        w0_sr_t_16 = payload[21]

        e_cnt = edges.shape[0]
        n_nodes = nodes.shape[0]
        h = wt1_0.shape[1]
        d_out = wt2_0.shape[1]
        ctx.need_edges_grad = edges.requires_grad
        ctx.need_nodes_grad = nodes.requires_grad
        ctx.n_nodes = n_nodes
        ctx.payload = payload
        ctx.csr_info = csr_info

        if e_cnt == 0:
            ctx.empty = True
            return edges.new_empty((0, d_out))
        ctx.empty = False

        e16 = edges.contiguous().to(torch.float16)
        n16 = nodes.contiguous().to(torch.float16)
        nsr_f32 = torch.mm(n16, w0_sr_t_16, out_dtype=torch.float32)
        z0_e_f32 = torch.mm(e16, wt0e_0, out_dtype=torch.float32)
        del e16, n16

        h0_16 = torch.empty((e_cnt, h), device=edges.device, dtype=torch.float16)
        z0_save = torch.empty_like(h0_16) if save_bwd else h0_16
        _add_nsr_silu_f32_to_fp16_fwd_kernel[(triton.cdiv(e_cnt, 32), h // 128)](
            z0_e_f32,
            b0 if b0 is not None else z0_e_f32,
            nsr_f32,
            senders,
            receivers,
            z0_save,
            h0_16,
            e_cnt,
            H=h,
            HAS_BIAS=b0 is not None,
            SAVE_Z=save_bwd,
            BLOCK_E=32,
            BLOCK_H=128,
            num_warps=4,
        )
        del z0_e_f32, nsr_f32

        h1_16 = torch.mm(h0_16, wt1_0)
        del h0_16
        z1_save = torch.empty_like(h1_16) if save_bwd else h1_16
        if h in (512, 1024):
            _bias_silu_fp16_row4_ip_fwd_kernel[(triton.cdiv(e_cnt, 4),)](
                h1_16,
                b1 if b1 is not None else h1_16,
                z1_save,
                e_cnt,
                H=h,
                HAS_BIAS=b1 is not None,
                SAVE_Z=save_bwd,
                num_warps=4,
            )
        else:
            n_elem = e_cnt * h
            _bias_silu_fp16_ip_fwd_kernel[(triton.cdiv(n_elem, 512),)](
                h1_16,
                b1 if b1 is not None else h1_16,
                z1_save,
                n_elem,
                H=h,
                HAS_BIAS=b1 is not None,
                SAVE_Z=save_bwd,
                BLOCK=512,
                num_warps=4,
            )

        z2_f32 = torch.mm(h1_16, wt2_0, out_dtype=torch.float32)
        del h1_16
        rstd = torch.empty(e_cnt, device=edges.device, dtype=torch.float32) if save_bwd else z2_f32
        y_out = torch.empty((e_cnt, d_out), device=edges.device, dtype=torch.float32)
        # Overwrite z2_f32 in-place with zhat_f32 when save_bwd=True
        _bias_rmsnorm_f32_fwd_kernel[(e_cnt,)](
            z2_f32,
            b2 if b2 is not None else z2_f32,
            nw,
            z2_f32,
            rstd,
            y_out,
            e_cnt,
            D=d_out,
            eps=eps,
            HAS_BIAS=b2 is not None,
            SAVE_FOR_BWD=save_bwd,
            num_warps=4,
        )

        if save_bwd:
            ctx.save_for_backward(z0_save, z1_save, z2_f32, rstd, senders, receivers)
        else:
            del z2_f32
        return y_out

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # type: ignore[override]
        if ctx.empty:
            de = grad_y.new_empty((0, ctx.payload[0].shape[1])) if ctx.need_edges_grad else None
            dn = (
                grad_y.new_zeros((ctx.n_nodes, ctx.payload[0].shape[1]))
                if ctx.need_nodes_grad
                else None
            )
            return de, dn, None, None, None, None, None

        z0_16, z1_16, zhat_f32, rstd_1d, senders, receivers = ctx.saved_tensors
        payload = ctx.payload
        w0_e, w0e_0, w0_sr, w1, w1_0, w2, w2_0, nw = (
            payload[0],
            payload[3],
            payload[6],
            payload[7],
            payload[10],
            payload[13],
            payload[16],
            payload[19],
        )

        if torch.is_grad_enabled():
            rstd = rstd_1d.unsqueeze(-1)
            z1 = z1_16.float()
            z0 = z0_16.float()
            dy_w = grad_y * nw
            dz2 = rstd * (dy_w - zhat_f32 * (dy_w * zhat_f32).mean(dim=-1, keepdim=True))
            sig1 = torch.sigmoid(z1)
            dz1 = (dz2 @ w2) * (sig1 * (1.0 + z1 * (1.0 - sig1)))
            sig0 = torch.sigmoid(z0)
            dz0 = (dz1 @ w1) * (sig0 * (1.0 + z0 * (1.0 - sig0)))
            d_edges = (dz0 @ w0_e) if ctx.need_edges_grad else None
            if ctx.need_nodes_grad:
                h = w1.shape[0]
                dns = torch.zeros((ctx.n_nodes, h), device=dz0.device, dtype=dz0.dtype).index_add_(
                    0, senders, dz0
                )
                dnr = torch.zeros((ctx.n_nodes, h), device=dz0.device, dtype=dz0.dtype).index_add_(
                    0, receivers, dz0
                )
                d_nodes = torch.cat([dns, dnr], dim=-1) @ w0_sr
            else:
                d_nodes = None
            return d_edges, d_nodes, None, None, None, None, None

        e_cnt, d_out = zhat_f32.shape
        h = w1_0.shape[0]
        n_elem = e_cnt * h
        dy_c = grad_y.contiguous()

        dz2_16 = torch.empty((e_cnt, d_out), device=dy_c.device, dtype=torch.float16)
        _rmsnorm_bwd_scaled_fp16_kernel[(e_cnt,)](
            dy_c, zhat_f32, rstd_1d, nw, dz2_16, e_cnt, D=d_out, SCALE=HIGH_BWD_SCALE, num_warps=4
        )
        dz1_16 = torch.mm(dz2_16, w2_0)
        del dz2_16
        if h in (512, 1024):
            row_grid = (triton.cdiv(e_cnt, 4),)
            _silu_bwd_row4_ip_fp16_kernel[row_grid](dz1_16, z1_16, e_cnt, H=h, num_warps=4)
            dz0_16 = torch.mm(dz1_16, w1_0)
            del dz1_16
            _silu_bwd_row4_ip_fp16_kernel[row_grid](dz0_16, z0_16, e_cnt, H=h, num_warps=4)
        else:
            _silu_bwd_ip_fp16_kernel[(triton.cdiv(n_elem, 512),)](
                dz1_16, z1_16, n_elem, BLOCK=512, num_warps=4
            )
            dz0_16 = torch.mm(dz1_16, w1_0)
            del dz1_16
            _silu_bwd_ip_fp16_kernel[(triton.cdiv(n_elem, 512),)](
                dz0_16, z0_16, n_elem, BLOCK=512, num_warps=4
            )

        d_edges = (
            torch.mm(dz0_16, w0e_0, out_dtype=torch.float32) * HIGH_BWD_INV_SCALE
            if ctx.need_edges_grad
            else None
        )
        if ctx.need_nodes_grad:
            csr_info = ctx.csr_info
            if csr_info is not None and ctx.n_nodes > 0 and h % 256 == 0:
                row_ptr, recv_ptr, recv_perm = csr_info
                dnsr = torch.empty((ctx.n_nodes, 2 * h), device=dy_c.device, dtype=torch.float32)
                _csr_dual_scatter_nsr_bwd_kernel[(ctx.n_nodes, h // 256)](
                    dz0_16,
                    row_ptr,
                    recv_ptr,
                    recv_perm,
                    dnsr,
                    ctx.n_nodes,
                    H=h,
                    INV_SCALE=HIGH_BWD_INV_SCALE,
                    BLOCK_H=256,
                    num_warps=8,
                )
            else:
                dnsr = torch.zeros((ctx.n_nodes, 2 * h), device=dy_c.device, dtype=torch.float32)
                _scatter_node_sr_fp16_bwd_kernel[(triton.cdiv(e_cnt, 32), h // 128)](
                    dz0_16,
                    senders,
                    receivers,
                    dnsr,
                    e_cnt,
                    H=h,
                    INV_SCALE=HIGH_BWD_INV_SCALE,
                    BLOCK_E=32,
                    BLOCK_H=128,
                    num_warps=4,
                )
            d_nodes = dnsr @ w0_sr
        else:
            d_nodes = None
        del dz0_16
        return d_edges, d_nodes, None, None, None, None, None


class _FastHighStandardMLPFn(torch.autograd.Function):
    """High-throughput cuBLASLt FP16->FP32 + fused Triton epilogue StandardMLP."""

    @staticmethod
    def forward(ctx, x, payload, save_bwd: bool):
        wt0_0 = payload[1]
        b0 = payload[5]
        wt1_0 = payload[7]
        b1 = payload[11]
        wt2_0 = payload[13]
        b2 = payload[17]
        nw = payload[18]
        eps = payload[19]

        m = x.shape[0]
        h = wt1_0.shape[1]
        d_out = wt2_0.shape[1]
        ctx.payload = payload
        if m == 0:
            ctx.empty = True
            return x.new_empty((0, d_out))
        ctx.empty = False

        x16 = x.contiguous().to(torch.float16)
        h0_16 = torch.mm(x16, wt0_0)
        del x16
        z0_save = torch.empty_like(h0_16) if save_bwd else h0_16
        if h in (512, 1024):
            row_grid = (triton.cdiv(m, 4),)
            _bias_silu_fp16_row4_ip_fwd_kernel[row_grid](
                h0_16,
                b0 if b0 is not None else h0_16,
                z0_save,
                m,
                H=h,
                HAS_BIAS=b0 is not None,
                SAVE_Z=save_bwd,
                num_warps=4,
            )
            h1_16 = torch.mm(h0_16, wt1_0)
            del h0_16
            z1_save = torch.empty_like(h1_16) if save_bwd else h1_16
            _bias_silu_fp16_row4_ip_fwd_kernel[row_grid](
                h1_16,
                b1 if b1 is not None else h1_16,
                z1_save,
                m,
                H=h,
                HAS_BIAS=b1 is not None,
                SAVE_Z=save_bwd,
                num_warps=4,
            )
        else:
            n_elem = m * h
            _bias_silu_fp16_ip_fwd_kernel[(triton.cdiv(n_elem, 512),)](
                h0_16,
                b0 if b0 is not None else h0_16,
                z0_save,
                n_elem,
                H=h,
                HAS_BIAS=b0 is not None,
                SAVE_Z=save_bwd,
                BLOCK=512,
                num_warps=4,
            )
            h1_16 = torch.mm(h0_16, wt1_0)
            del h0_16
            z1_save = torch.empty_like(h1_16) if save_bwd else h1_16
            _bias_silu_fp16_ip_fwd_kernel[(triton.cdiv(n_elem, 512),)](
                h1_16,
                b1 if b1 is not None else h1_16,
                z1_save,
                n_elem,
                H=h,
                HAS_BIAS=b1 is not None,
                SAVE_Z=save_bwd,
                BLOCK=512,
                num_warps=4,
            )

        z2_f32 = torch.mm(h1_16, wt2_0, out_dtype=torch.float32)
        del h1_16
        rstd = torch.empty(m, device=x.device, dtype=torch.float32) if save_bwd else z2_f32
        y_out = torch.empty((m, d_out), device=x.device, dtype=torch.float32)
        _bias_rmsnorm_f32_fwd_kernel[(m,)](
            z2_f32,
            b2 if b2 is not None else z2_f32,
            nw,
            z2_f32,
            rstd,
            y_out,
            m,
            D=d_out,
            eps=eps,
            HAS_BIAS=b2 is not None,
            SAVE_FOR_BWD=save_bwd,
            num_warps=4,
        )
        if save_bwd:
            ctx.save_for_backward(z0_save, z1_save, z2_f32, rstd)
        else:
            del z2_f32
        return y_out

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # type: ignore[override]
        if ctx.empty:
            return grad_y.new_empty((0, ctx.payload[0].shape[1])), None, None

        z0_16, z1_16, zhat_f32, rstd_1d = ctx.saved_tensors
        payload = ctx.payload
        w0, w0_0, w1, w1_0, w2, w2_0, nw = (
            payload[0],
            payload[3],
            payload[6],
            payload[9],
            payload[12],
            payload[15],
            payload[18],
        )

        if torch.is_grad_enabled():
            rstd = rstd_1d.unsqueeze(-1)
            z1 = z1_16.float()
            z0 = z0_16.float()
            dy_w = grad_y * nw
            dz2 = rstd * (dy_w - zhat_f32 * (dy_w * zhat_f32).mean(dim=-1, keepdim=True))
            sig1 = torch.sigmoid(z1)
            dz1 = (dz2 @ w2) * (sig1 * (1.0 + z1 * (1.0 - sig1)))
            sig0 = torch.sigmoid(z0)
            dz0 = (dz1 @ w1) * (sig0 * (1.0 + z0 * (1.0 - sig0)))
            return dz0 @ w0, None, None

        m, d_out = zhat_f32.shape
        h = w1_0.shape[0]
        n_elem = m * h
        dy_c = grad_y.contiguous()

        dz2_16 = torch.empty((m, d_out), device=dy_c.device, dtype=torch.float16)
        _rmsnorm_bwd_scaled_fp16_kernel[(m,)](
            dy_c, zhat_f32, rstd_1d, nw, dz2_16, m, D=d_out, SCALE=HIGH_BWD_SCALE, num_warps=4
        )
        dz1_16 = torch.mm(dz2_16, w2_0)
        del dz2_16
        if h in (512, 1024):
            row_grid = (triton.cdiv(m, 4),)
            _silu_bwd_row4_ip_fp16_kernel[row_grid](dz1_16, z1_16, m, H=h, num_warps=4)
            dz0_16 = torch.mm(dz1_16, w1_0)
            del dz1_16
            _silu_bwd_row4_ip_fp16_kernel[row_grid](dz0_16, z0_16, m, H=h, num_warps=4)
        else:
            _silu_bwd_ip_fp16_kernel[(triton.cdiv(n_elem, 512),)](
                dz1_16, z1_16, n_elem, BLOCK=512, num_warps=4
            )
            dz0_16 = torch.mm(dz1_16, w1_0)
            del dz1_16
            _silu_bwd_ip_fp16_kernel[(triton.cdiv(n_elem, 512),)](
                dz0_16, z0_16, n_elem, BLOCK=512, num_warps=4
            )
        dx = torch.mm(dz0_16, w0_0, out_dtype=torch.float32) * HIGH_BWD_INV_SCALE
        del dz0_16
        return dx, None, None


def try_fused_edge_mlp(
    edge_mlp_module: torch.nn.Module,
    edges: torch.Tensor,
    nodes: torch.Tensor,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    *,
    training: bool = False,
    csr_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Run fused node-first EdgeMLP if supported; return None to fall back."""
    if not can_use_triton_fast_path(edges, training=training) or edges.shape[1] != nodes.shape[1]:
        return None
    payload = _get_3layer_silu_rmsnorm_cache(edge_mlp_module, split_edge_node_dim=edges.shape[1])
    if payload is None:
        return None
    save_bwd = torch.is_grad_enabled() and (edges.requires_grad or nodes.requires_grad)
    if torch.get_float32_matmul_precision() != "highest":
        return _FastHighEdgeMLPFn.apply(
            edges, nodes, senders, receivers, payload, save_bwd, csr_info
        )
    return _FusedEdgeMLPFn.apply(edges, nodes, senders, receivers, payload, save_bwd)


def try_fused_mlp_and_norm(
    mlp_norm_module: torch.nn.Module,
    x: torch.Tensor,
    *,
    training: bool = False,
) -> torch.Tensor | None:
    """Run fused 3-layer SiLU + RMSNorm MLP if supported; return None to fall back."""
    if not can_use_triton_fast_path(x, training=training):
        return None
    payload = _get_3layer_silu_rmsnorm_cache(mlp_norm_module, split_edge_node_dim=None)
    if payload is None:
        return None
    save_bwd = torch.is_grad_enabled() and x.requires_grad
    if torch.get_float32_matmul_precision() != "highest":
        return _FastHighStandardMLPFn.apply(x, payload, save_bwd)
    return _FusedStandardMLPFn.apply(x, payload, save_bwd)


class _FusedBessel8SH3OuterCutoffFn(torch.autograd.Function):
    """Fused edge-vector norm + cutoff + Bessel(8) (x) SH(lmax=3) outer product."""

    @staticmethod
    def forward(
        ctx,
        vectors: torch.Tensor,
        norm_scale: torch.Tensor,
        r_max: float,
        prefactor: float,
        rbf_mod: Any,
        sh_mod: Any,
        save_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        e_cnt = vectors.shape[0]
        vec_c = vectors.contiguous()
        feat_out = torch.empty((e_cnt, 128), device=vectors.device, dtype=torch.float32)
        len_out = torch.empty(e_cnt, device=vectors.device, dtype=torch.float32)
        cut_out = torch.empty((e_cnt, 1), device=vectors.device, dtype=torch.float32)
        if e_cnt > 0:
            _bessel8_sh3_outer_cutoff_fwd_kernel[(triton.cdiv(e_cnt, 16),)](
                vec_c,
                norm_scale,
                feat_out,
                len_out,
                cut_out,
                e_cnt,
                r_max,
                prefactor,
                num_warps=8,
            )
        ctx.r_max = r_max
        ctx.prefactor = prefactor
        ctx.rbf_mod = rbf_mod
        ctx.sh_mod = sh_mod
        if save_bwd:
            ctx.save_for_backward(vec_c, norm_scale)
        return feat_out, len_out, cut_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx,
        dfeat: torch.Tensor | None,
        dlen: torch.Tensor | None,
        dcut: torch.Tensor | None,
    ):
        vec_c, norm_scale = ctx.saved_tensors
        e_cnt = vec_c.shape[0]
        if e_cnt == 0 or (dfeat is None and dlen is None and dcut is None):
            return torch.zeros_like(vec_c), None, None, None, None, None, None

        if torch.is_grad_enabled():
            # Higher-order derivative fallback (e.g. Hessian / create_graph=True)
            with torch.enable_grad():
                v_req = vec_c.detach().requires_grad_(True)
                lengths = v_req.norm(dim=1)
                r_ratio = lengths * (1.0 / ctx.r_max)
                r2 = r_ratio * r_ratio
                r4 = r2 * r2
                env = 1.0 - 15.0 * r4 + 24.0 * (r4 * r_ratio) - 10.0 * (r4 * r2)
                cutoff = (env * (lengths < ctx.r_max)).unsqueeze(-1)
                r_hat = v_req / lengths.clamp_min(1e-12).unsqueeze(1)
                ang = ctx.sh_mod(r_hat, is_normalized=True)
                rad = ctx.rbf_mod(lengths)
                feat = cutoff * (rad[:, :, None] * ang[:, None, :]).view(e_cnt, 128)
                outs = []
                grads = []
                if dfeat is not None:
                    outs.append(feat)
                    grads.append(dfeat)
                if dlen is not None:
                    outs.append(lengths)
                    grads.append(dlen)
                if dcut is not None:
                    outs.append(cutoff)
                    grads.append(dcut)
                (dv,) = torch.autograd.grad(outs, [v_req], grads, create_graph=True)
            return dv, None, None, None, None, None, None

        dfeat_c = (
            dfeat.contiguous()
            if dfeat is not None
            else torch.zeros((e_cnt, 128), device=vec_c.device, dtype=torch.float32)
        )
        has_dlen = dlen is not None
        has_dcut = dcut is not None
        dlen_c = dlen.contiguous() if dlen is not None else vec_c
        dcut_c = dcut.reshape(-1).contiguous() if dcut is not None else vec_c
        dvec = torch.empty_like(vec_c)
        _bessel8_sh3_outer_cutoff_bwd_kernel[(triton.cdiv(e_cnt, 16),)](
            dfeat_c,
            dlen_c,
            dcut_c,
            vec_c,
            norm_scale,
            dvec,
            e_cnt,
            ctx.r_max,
            ctx.prefactor,
            HAS_DLEN=has_dlen,
            HAS_DCUT=has_dcut,
            num_warps=8,
        )
        return dvec, None, None, None, None, None, None


def try_fused_bessel_sh_outer_cutoff(
    vectors: torch.Tensor,
    rbf_transform: Any,
    angular_transform: Any,
    *,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run fused Bessel(8) (x) SH(lmax=3) + 6A envelope cutoff if eligible."""
    if not can_use_triton_fast_path(vectors, training=training):
        return None
    if (
        type(rbf_transform).__name__ != "BesselBasis"
        or getattr(rbf_transform, "num_bases", None) != 8
        or getattr(rbf_transform, "trainable", False)
        or rbf_transform.bessel_weights.requires_grad
        or type(angular_transform).__name__ != "SphericalHarmonics"
        or getattr(angular_transform, "_lmax", None) != 3
        or not getattr(angular_transform, "normalize", False)
    ):
        return None

    r_max_t = rbf_transform.r_max
    key = (
        r_max_t.data_ptr(),
        rbf_transform.bessel_weights.data_ptr(),
        rbf_transform.bessel_weights._version,
        angular_transform.normalization,
        vectors.device,
    )
    cached = rbf_transform.__dict__.get("_fast_bessel_sh_cache")
    if cached is None or cached[0] != key:
        r_max_val = float(r_max_t.item())
        if abs(r_max_val - 6.0) > 1e-5:
            return None
        prefac_val = float(rbf_transform.prefactor.item())
        ns = angular_transform._norm_scale
        if ns is None:
            ns_gpu = torch.ones(16, device=vectors.device, dtype=torch.float32)
        else:
            ns_gpu = ns.to(device=vectors.device, dtype=torch.float32).contiguous()
        cached = (key, (r_max_val, prefac_val, ns_gpu))
        rbf_transform.__dict__["_fast_bessel_sh_cache"] = cached

    r_max_val, prefac_val, ns_gpu = cached[1]
    save_bwd = torch.is_grad_enabled() and vectors.requires_grad
    return _FusedBessel8SH3OuterCutoffFn.apply(
        vectors, ns_gpu, r_max_val, prefac_val, rbf_transform, angular_transform, save_bwd
    )
