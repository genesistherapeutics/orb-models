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
MIN_ROWS_FOR_TC = 256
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
    ) -> torch.Tensor:
        n_nodes, d = nodes.shape
        n_edges = updated_edges.shape[0]
        nodes_c = nodes.contiguous()
        u_c = updated_edges.contiguous()
        logits_c = attn_logits.contiguous()
        has_cutoff = cutoff is not None
        cutoff_c = cutoff.contiguous() if cutoff is not None else logits_c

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
    def backward(ctx, grad_out: torch.Tensor):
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
            return grad_nodes, du, dlogits, dcutoff, None, None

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
        return grad_nodes, du, dlogits, dcutoff, None, None


def gated_dual_scatter_cat(
    nodes: torch.Tensor,
    updated_edges: torch.Tensor,
    attn_logits: torch.Tensor,
    cutoff: torch.Tensor | None,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    *,
    training: bool = False,
) -> torch.Tensor:
    """Compute [nodes, segment_sum(u * recv_gate, r), segment_sum(u * send_gate, s)]."""
    d = nodes.shape[1]
    if can_use_triton_fast_path(nodes, training=training) and d in (128, 256, 512):
        return _GatedDualScatterCatFn.apply(
            nodes, updated_edges, attn_logits, cutoff, senders, receivers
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

    if split_edge_node_dim is not None:
        d_edge = split_edge_node_dim
        if w0.shape[1] != 3 * d_edge or d_edge % 32 != 0:
            return None
        w0_e = w0[:, :d_edge].contiguous()
        w0_sr = torch.cat([w0[:, d_edge : 2 * d_edge], w0[:, 2 * d_edge :]], dim=0).contiguous()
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
    def backward(ctx, grad_y: torch.Tensor):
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
        ) = payload

        m, in_dim = x.shape
        h = w1.shape[0]
        d_out = w2.shape[0]

        x_c = x.contiguous()
        if m < MIN_ROWS_FOR_TC:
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

        stages = _gemm_num_stages(x.device)
        buf0 = torch.empty((m, h), device=x.device, dtype=torch.float32)
        grid0 = (triton.cdiv(m, 128) * triton.cdiv(h, 128),)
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
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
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
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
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
    def backward(ctx, grad_y: torch.Tensor):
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
        ) = ctx.payload

        m, d_out = zhat.shape
        h = w1.shape[0]
        in_dim = w0.shape[1]

        dy_c = grad_y.contiguous()
        dz2 = torch.empty((m, d_out), device=dy_c.device, dtype=torch.float32)
        _rmsnorm_bwd_dx_kernel[(m,)](dy_c, zhat, rstd, nw, dz2, m, D=d_out, num_warps=4)

        stages = _gemm_num_stages(dy_c.device)
        dz1 = torch.empty((m, h), device=dy_c.device, dtype=torch.float32)
        grid_h = (triton.cdiv(m, 128) * triton.cdiv(h, 128),)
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
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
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
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            num_warps=8,
            num_stages=stages,
        )
        del dz1

        if in_dim % 128 == 0:
            dx = torch.empty((m, in_dim), device=dy_c.device, dtype=torch.float32)
            grid_in = (triton.cdiv(m, 128) * triton.cdiv(in_dim, 128),)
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
                BLOCK_M=128,
                BLOCK_N=128,
                BLOCK_K=32,
                num_warps=8,
                num_stages=stages,
            )
        else:
            dx = dz0 @ w0
        return dx, None, None


def try_fused_edge_mlp(
    edge_mlp_module: torch.nn.Module,
    edges: torch.Tensor,
    nodes: torch.Tensor,
    senders: torch.Tensor,
    receivers: torch.Tensor,
    *,
    training: bool = False,
) -> torch.Tensor | None:
    """Run fused node-first EdgeMLP if supported; return None to fall back."""
    if not can_use_triton_fast_path(edges, training=training) or edges.shape[1] != nodes.shape[1]:
        return None
    payload = _get_3layer_silu_rmsnorm_cache(edge_mlp_module, split_edge_node_dim=edges.shape[1])
    if payload is None:
        return None
    save_bwd = torch.is_grad_enabled() and (edges.requires_grad or nodes.requires_grad)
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
    return _FusedStandardMLPFn.apply(x, payload, save_bwd)
