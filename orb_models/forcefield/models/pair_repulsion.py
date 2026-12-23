import ase
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from orb_models.common.atoms.batch.graph_batch import AtomGraphs
from orb_models.common.models import segment_ops
from orb_models.forcefield.models.forcefield_utils import stress_from_neg_virials

if HAS_TRITON:

    @triton.jit
    def _zbl_p6_fwd_bwd_kernel(
        lengths_ptr,
        senders_ptr,
        receivers_ptr,
        z_ptr,
        cov_radii_ptr,
        bidx_ptr,
        sys_e_f64_ptr,
        dl_out_ptr,
        E,
        HAS_BATCH: tl.constexpr,
        NEED_GRAD: tl.constexpr,
    ):
        """Zero-sync sparse-in-register ZBL (p=6) energy + dE/d(length) kernel."""
        pid = tl.program_id(0)
        offs = pid * 128 + tl.arange(0, 128)
        mask = offs < E

        r = tl.load(lengths_ptr + offs, mask=mask, other=100.0)
        s = tl.load(senders_ptr + offs, mask=mask, other=0)
        rv = tl.load(receivers_ptr + offs, mask=mask, other=0)
        zu = tl.load(z_ptr + s, mask=mask, other=0) + 1
        zv = tl.load(z_ptr + rv, mask=mask, other=0) + 1
        rmax = tl.load(cov_radii_ptr + zu, mask=mask, other=0.0) + tl.load(
            cov_radii_ptr + zv, mask=mask, other=0.0
        )

        active = mask & (r < rmax) & (r > 1e-12)
        # Fast exit for entire 128-edge CTA when zero covalent pairs are inside r_max (~95% of CTAs!)
        if tl.sum(active.to(tl.int32), axis=0) == 0:
            if NEED_GRAD:
                tl.store(dl_out_ptr + offs, tl.zeros((128,), dtype=tl.float32), mask=mask)
            return

        zu_f = zu.to(tl.float32)
        zv_f = zv.to(tl.float32)
        a = (0.4543 * 0.529) / (libdevice.pow(zu_f, 0.300) + libdevice.pow(zv_f, 0.300))
        safe_r = tl.where(active, r, 1.0)
        safe_rmax = tl.where(active, rmax, 1.0)
        x_a = safe_r / a

        e0 = tl.exp(-3.2 * x_a) * 0.1818
        e1 = tl.exp(-0.9423 * x_a) * 0.5099
        e2 = tl.exp(-0.4028 * x_a) * 0.2802
        e3 = tl.exp(-0.2016 * x_a) * 0.02817
        phi = e0 + e1 + e2 + e3

        coul = 14.3996 * zu_f * zv_f / safe_r
        v_raw = coul * phi

        u = safe_r / safe_rmax
        u2 = u * u
        u4 = u2 * u2
        u6 = u4 * u2
        env = 1.0 - 28.0 * u6 + 48.0 * (u6 * u) - 21.0 * (u6 * u2)
        v_edge = tl.where(active, 0.5 * v_raw * env, 0.0)

        if HAS_BATCH:
            bi = tl.load(bidx_ptr + s, mask=active, other=0)
            tl.atomic_add(sys_e_f64_ptr + bi, v_edge.to(tl.float64), mask=active)
        else:
            cta_sum = tl.sum(v_edge.to(tl.float64), axis=0)
            lane = tl.arange(0, 128)
            tl.atomic_add(
                sys_e_f64_ptr + tl.zeros((128,), dtype=tl.int32),
                tl.where(lane == 0, cta_sum, 0.0),
                mask=(lane == 0),
            )

        if NEED_GRAD:
            dphi_da = -(3.2 * e0 + 0.9423 * e1 + 0.4028 * e2 + 0.2016 * e3) / a
            dv_raw = -v_raw / safe_r + coul * dphi_da
            u5 = u4 * u
            denv = (-168.0 * u5 + 336.0 * u6 - 168.0 * (u6 * u)) / safe_rmax
            dl = tl.where(active, 0.5 * (dv_raw * env + v_raw * denv), 0.0)
            tl.store(dl_out_ptr + offs, dl, mask=mask)


class _FastZBLFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        lengths,
        senders,
        receivers,
        atomic_numbers,
        cov_radii,
        node_bidx,
        n_sys: int,
        need_grad: bool,
    ):
        e_cnt = lengths.shape[0]
        sys_e_f64 = torch.zeros(n_sys, device=lengths.device, dtype=torch.float64)
        dl = torch.empty_like(lengths) if need_grad else lengths
        if e_cnt > 0:
            is_batch = n_sys > 1
            bidx_i32 = (
                node_bidx.to(device=lengths.device, dtype=torch.int32).contiguous()
                if is_batch
                else senders
            )
            _zbl_p6_fwd_bwd_kernel[(triton.cdiv(e_cnt, 128),)](
                lengths.contiguous(),
                senders.contiguous(),
                receivers.contiguous(),
                atomic_numbers.contiguous(),
                cov_radii.contiguous(),
                bidx_i32,
                sys_e_f64,
                dl,
                e_cnt,
                HAS_BATCH=is_batch,
                NEED_GRAD=need_grad,
                num_warps=4,
            )
        ctx.is_batch = n_sys > 1
        if need_grad:
            b_edge = (
                node_bidx.to(device=lengths.device, dtype=torch.long)[senders]
                if n_sys > 1
                else None
            )
            ctx.b_edge = b_edge
            ctx.save_for_backward(dl)
        return sys_e_f64.to(lengths.dtype)

    @staticmethod
    def backward(ctx, grad_e: torch.Tensor):  # type: ignore[override]
        (dl,) = ctx.saved_tensors
        if ctx.is_batch:
            scale = grad_e.index_select(0, ctx.b_edge)
        else:
            scale = grad_e.reshape(1)
        return dl * scale, None, None, None, None, None, None, None


class ZBLBasis(torch.nn.Module):
    """Implementation of the Ziegler-Biersack-Littmark (ZBL) potential.

    with a polynomial cutoff envelope.
    Includes direct calculation of forces and virial stress.
    """

    p: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor
    a_exp: torch.Tensor
    a_prefactor: torch.Tensor
    covalent_radii: torch.Tensor

    def __init__(
        self,
        p: int = 6,
        node_aggregation: str = "sum",
        compute_gradients: bool = False,
    ):
        super().__init__()
        self.node_aggregation = node_aggregation
        self.compute_gradients = compute_gradients
        self._p_int = int(p)

        # Pre-calculate the p coefficients for the ZBL potential
        self.register_buffer(
            "c",
            torch.tensor(
                [0.1818, 0.5099, 0.2802, 0.02817], dtype=torch.get_default_dtype()
            ).unsqueeze(1),
            persistent=False,
        )
        # Exponential factors for ZBL
        self.register_buffer(
            "d",
            torch.tensor([3.2, 0.9423, 0.4028, 0.2016], dtype=torch.get_default_dtype()).unsqueeze(
                1
            ),
            persistent=False,
        )
        self.register_buffer("p", torch.tensor(p, dtype=torch.int), persistent=False)
        self.register_buffer(
            "covalent_radii",
            torch.tensor(
                ase.data.covalent_radii,
                dtype=torch.get_default_dtype(),
            ),
            persistent=False,
        )
        self.register_buffer("a_exp", torch.tensor(0.300), persistent=False)
        self.register_buffer("a_prefactor", torch.tensor(0.4543), persistent=False)

    def forward(
        self,
        batch: AtomGraphs,
        *,
        edge_lengths: torch.Tensor | None = None,
        compute_gradients: bool | None = None,
    ) -> dict:
        """Forward pass with energy, forces, and stress calculation.

        Args:
            batch: The input atom graphs.
            edge_lengths: Optional precomputed edge lengths of shape (n_edges,).
            compute_gradients: Optional per-call override for gradient/stress calculation.

        Returns:
            dict: Dictionary containing energy, forces, and stress tensor.
        """
        do_gradients = (
            self.compute_gradients
            if compute_gradients is None
            else (self.compute_gradients and compute_gradients)
        )
        senders = batch.senders
        receivers = batch.receivers
        if "atomic_numbers" in batch.node_features:
            atomic_numbers = batch.node_features["atomic_numbers"]
        else:
            atomic_numbers = torch.argmax(batch.node_features["atomic_numbers_embedding"], dim=1)

        vectors = batch.edge_features["vectors"]
        x = vectors.norm(dim=1) if edge_lengths is None else edge_lengths
        if (
            HAS_TRITON
            and not do_gradients
            and self._p_int == 6
            and self.node_aggregation == "sum"
            and x.is_cuda
            and x.dtype == torch.float32
            and not torch.compiler.is_compiling()
            and not (self.training and x.requires_grad)
        ):
            need_grad = torch.is_grad_enabled() and x.requires_grad
            energy = _FastZBLFn.apply(
                x,
                senders,
                receivers,
                atomic_numbers,
                self.covalent_radii,
                batch.node_batch_index,
                batch.n_node.shape[0],
                need_grad,
            )
            return {"energy": energy}

        n_nodes = atomic_numbers.shape[0]
        Z_u = atomic_numbers[senders] + 1
        Z_v = atomic_numbers[receivers] + 1

        # Calculate ZBL screening distance
        a = (
            self.a_prefactor  # type: ignore
            * 0.529
            / (torch.pow(Z_u, self.a_exp) + torch.pow(Z_v, self.a_exp))  # type: ignore
        )

        # ZBL potential calculation
        r_over_a = x / a

        exp_term = torch.exp(-self.d * r_over_a.unsqueeze(0))
        phi = torch.sum(self.c * exp_term, dim=0)

        # Potential without envelope
        coulomb_term = 14.3996 * Z_u * Z_v / x
        v_edges_raw = coulomb_term * phi

        # Cutoff envelope
        r_max = self.covalent_radii[Z_u] + self.covalent_radii[Z_v]
        if do_gradients:
            envelope, denvelope_dr = self._polynomial_cutoff_with_derivative(x, r_max, self.p)
        elif self._p_int == 6:
            mask = (x < r_max).to(dtype=x.dtype)
            r_ratio = x / r_max
            r2 = r_ratio * r_ratio
            r4 = r2 * r2
            r6 = r4 * r2
            envelope = (1.0 - 28.0 * r6 + 48.0 * (r6 * r_ratio) - 21.0 * (r6 * r2)) * mask
            denvelope_dr = envelope
        else:
            envelope, denvelope_dr = self._polynomial_cutoff_with_derivative(x, r_max, self.p)

        # Apply envelope to potential and its derivative (product rule)
        v_edges = 0.5 * v_edges_raw * envelope

        if not do_gradients and self.node_aggregation == "sum":
            edge_sys_idx = batch.node_batch_index.to(device=senders.device)[senders]
            energy = segment_ops.segment_sum(v_edges, edge_sys_idx, batch.n_node.shape[0])
        else:
            V_ZBL = segment_ops.segment_sum(
                v_edges,
                senders,
                n_nodes,
            )
            energy = segment_ops.aggregate_nodes(
                V_ZBL,
                batch.n_node,
                reduction=self.node_aggregation,
                node_batch_index=batch.node_batch_index,
            )

        output = {"energy": energy}

        if do_gradients:
            r_hat = vectors / x.unsqueeze(1)
            # Derivative of potential without envelope
            # d/dr(1/r * phi) = -1/r^2 * phi + 1/r * dphi/dr
            # dphi/dr = dphi/d(r/a) * d(r/a)/dr = dphi/d(r/a) * 1/a
            dphi_dr_over_a = torch.sum(-self.d * self.c * exp_term, dim=0)
            dphi_dr = dphi_dr_over_a / a

            dv_dr_raw = -coulomb_term / x * phi + coulomb_term * dphi_dr
            dv_dr = 0.5 * (dv_dr_raw * envelope + v_edges_raw * denvelope_dr)

            # Calculate per-edge forces (magnitude of force along the bond)
            force_magnitudes = -dv_dr  # Force = -∇V

            # Calculate force vectors (F_ij is force on atom i due to atom j)
            force_vectors = force_magnitudes.unsqueeze(1) * r_hat

            # Accumulate forces for each atom (F_i = sum_j F_ij)
            # Need to handle both sender and receiver contributions
            forces = torch.zeros(
                (n_nodes, 3), device=force_vectors.device, dtype=force_vectors.dtype
            )

            # Force on sender from receiver
            forces.index_add_(0, senders, -force_vectors)
            # Force on receiver from sender (equal and opposite)
            forces.index_add_(0, receivers, force_vectors)

            # Calculate virial stress tensor
            # σ = -1/V ∑_{i<j} r_ij ⊗ F_ij
            # Compute outer products for stress tensor
            # Create stress tensor of shape [batch_size, 3, 3]
            stress_per_edge = -torch.einsum("bi,bj->bij", vectors, force_vectors)

            neg_virials = segment_ops.aggregate_nodes(  # actually aggregates over edges
                stress_per_edge,
                batch.n_edge,
                reduction="sum",
            )
            stress = stress_from_neg_virials(neg_virials, batch.system_features["cell"])

            output["forces"] = forces
            output["stress"] = stress

        return output

    def _polynomial_cutoff_with_derivative(self, r, r_max, p):
        """Polynomial cutoff function with its derivative.

        Implements the specific polynomial cutoff:
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * (r / r_max)^p
            + p * (p + 2.0) * (r / r_max)^(p + 1)
            - (p * (p + 1.0) / 2) * (r / r_max)^(p + 2)
        )

        Args:
            r: Distances
            r_max: Cutoff radius
            p: Polynomial power

        Returns:
            tuple: (envelope, derivative)
        """
        p_float = p.to(torch.float32)

        # Mask for r < r_max
        mask = (r < r_max).float()
        r_ratio = r / r_max

        # Calculate envelope according to the specified formula
        envelope = (
            1.0
            - ((p_float + 1.0) * (p_float + 2.0) / 2.0) * torch.pow(r_ratio, p_float)
            + p_float * (p_float + 2.0) * torch.pow(r_ratio, p_float + 1.0)
            - (p_float * (p_float + 1.0) / 2.0) * torch.pow(r_ratio, p_float + 2.0)
        ) * mask

        # Calculate derivative of envelope with respect to r
        term1_deriv = (
            -((p_float + 1.0) * (p_float + 2.0) * p_float / 2.0)
            * torch.pow(r_ratio, p_float - 1.0)
            * (1.0 / r_max)
        )

        term2_deriv = (
            p_float
            * (p_float + 2.0)
            * (p_float + 1.0)
            * torch.pow(r_ratio, p_float)
            * (1.0 / r_max)
        )

        term3_deriv = (
            -(p_float * (p_float + 1.0) * (p_float + 2.0) / 2.0)
            * torch.pow(r_ratio, p_float + 1.0)
            * (1.0 / r_max)
        )

        denvelope_dr = (term1_deriv + term2_deriv + term3_deriv) * mask

        return envelope, denvelope_dr

    def __repr__(self):
        """Text representation of module."""
        return f"{self.__class__.__name__}(c={self.c})"
