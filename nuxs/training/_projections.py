"""Gated expert projections and their live-route autograd operators."""

from typing import Protocol

import torch

from .._ops import Function, custom_op
from ..contract import GATED_ACTIVATIONS, GatedActivation


# Register custom ops on CPU too; only their CUDA implementations need QuACK and Triton.
@custom_op("nuxs::live_token_reduce", mutates_args=())
def _live_token_reduce(
    routes: torch.Tensor,
    scores: torch.Tensor | None,
    reverse_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Offset-bounded reduction writes zeros for empty tokens without reading routes."""
    from ._reduce import gather_and_sum

    tokens = token_offsets.numel() - 1
    hidden = routes.size(1)
    out = torch.empty((tokens, hidden), dtype=routes.dtype, device=routes.device)
    if tokens != 0 and hidden != 0:
        with torch.cuda.device(routes.device):
            gather_and_sum(routes, scores, out, reverse_indices, token_offsets, tokens, top_k, hidden)
    return out


@_live_token_reduce.register_fake
def _live_token_reduce_fake(
    routes: torch.Tensor,
    scores: torch.Tensor | None,
    reverse_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    return torch.empty((token_offsets.numel() - 1, routes.size(1)), dtype=routes.dtype, device=routes.device)


@custom_op("nuxs::live_down_backward_act", mutates_args={"dh", "ds", "a_prime"})
def live_down_backward_act(
    dout: torch.Tensor,
    h: torch.Tensor,
    w2: torch.Tensor,
    dh: torch.Tensor,
    ds: torch.Tensor,
    a_prime: torch.Tensor,
    topk_scores: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    activation_type: str,
) -> None:
    """Bias-free down projection backward for live-prefix metadata, including MoonEP recompute consumers."""
    from nuxs_kernels.quack.gemm_interface import gemm_dgated

    from ._reduce import permute_live_scores

    if activation_type not in GATED_ACTIVATIONS:
        raise ValueError(f"unsupported activation {activation_type!r}")
    with torch.cuda.device(dout.device):
        # Only the live prefix is initialized; QuACK uses the same expert offsets.
        grouped_scores = torch.empty_like(topk_scores)
        permute_live_scores(topk_scores, grouped_scores, s_scatter_idx, expert_frequency_offset, scatter=False)
        # QuACK stores preactivations and dh interleaved even for concatenated weights.
        _, _, grouped_ds = gemm_dgated(
            dout,
            w2.permute(2, 0, 1),
            PreAct=h,
            activation=activation_type,
            dx_out=dh,
            postact_out=a_prime,
            colvec_scale=grouped_scores,
            colvec_reduce=True,
            cu_seqlens_m=expert_frequency_offset,
            A_idx=x_gather_idx,
            dynamic_scheduler=False,
        )
        permute_live_scores(grouped_ds, ds, s_scatter_idx, expert_frequency_offset, scatter=True)


def _expert_weight_grad(
    tokens: torch.Tensor,
    expert_grad: torch.Tensor,
    out: torch.Tensor,
    offsets: torch.Tensor,
    gather: torch.Tensor,
    *,
    concat_layout: bool = False,
) -> None:
    # The grouped K reduction overwrites every output bank, including empty experts.
    from nuxs_kernels.quack.gemm_interface import gemm

    gemm(
        tokens.T,
        expert_grad,
        out=out,
        cu_seqlens_k=offsets,
        A_idx=gather,
        dynamic_scheduler=False,
        concat_layout=("out",) if concat_layout else None,
    )


class _UpContext(Protocol):
    top_k: int
    saved_tensors: tuple[torch.Tensor, ...]

    def mark_non_differentiable(self, *tensors: torch.Tensor) -> None: ...
    def set_materialize_grads(self, value: bool) -> None: ...
    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _DownContext(Protocol):
    activation: GatedActivation
    saved_tensors: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    # PyTorch preserves the None preactivation slot in inference mode.
    def save_for_backward(self, h: torch.Tensor | None, *tensors: torch.Tensor) -> None: ...


# Projection code adapts the bias-free QuACK path from Dao-AILab/sonic-moe (3a03559).
# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao.
# See licenses/SonicMoE-LICENSE for the terms on this portion.
class LiveUpProjection(Function):
    """Compute gated activations; reduce input gradients over live routes."""

    @staticmethod
    def forward(
        ctx: _UpContext,
        x: torch.Tensor,
        w1: torch.Tensor,
        expert_offsets: torch.Tensor,
        gather_indices: torch.Tensor,
        reverse_indices: torch.Tensor,
        token_offsets: torch.Tensor,
        top_k: int,
        inference: bool,
        activation: GatedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from nuxs_kernels.quack.gemm_interface import gemm_gated

        capacity = x.size(0) * top_k
        intermediate = w1.size(0) // 2
        a = torch.empty((capacity, intermediate), dtype=x.dtype, device=x.device)
        h = None if inference else torch.empty((capacity, 2 * intermediate), dtype=x.dtype, device=x.device)
        gemm_gated(
            x,
            w1.permute(2, 1, 0),
            activation=activation,
            cu_seqlens_m=expert_offsets,
            A_idx=gather_indices,
            preact_out=h,
            postact_out=a,
            store_preact=not inference,
            concat_layout=("B",),
        )
        # The fused down backward supplies the gradient for h, not for a.
        ctx.mark_non_differentiable(a)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, w1, expert_offsets, gather_indices, reverse_indices, token_offsets)
        ctx.top_k = top_k
        return a, h

    @staticmethod
    def backward(ctx: _UpContext, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        from nuxs_kernels.quack.gemm_interface import gemm

        # PyTorch passes one gradient per forward output. The first slot is unused:
        # the down projection already differentiated the gate and passed us dh.
        _, dh = grad_outputs
        if dh is None:
            raise RuntimeError("Up projection backward requires a preactivation gradient")
        x, w1, expert_offsets, gather_indices, reverse_indices, token_offsets = ctx.saved_tensors
        dx_expanded = torch.empty((dh.size(0), x.size(1)), dtype=dh.dtype, device=dh.device)
        dw1 = torch.empty_like(w1)
        gemm(
            dh,
            w1.permute(2, 0, 1),
            cu_seqlens_m=expert_offsets,
            dynamic_scheduler=False,
            out=dx_expanded,
            concat_layout=("B",),
        )
        _expert_weight_grad(x, dh, dw1.permute(2, 1, 0), expert_offsets, gather_indices, concat_layout=True)
        dx = _live_token_reduce(dx_expanded, None, reverse_indices, token_offsets, ctx.top_k)
        return dx, dw1, None, None, None, None, None, None, None


class LiveDownProjection(Function):
    """Project expert activations and reduce only live routes."""

    @staticmethod
    def forward(
        ctx: _DownContext,
        a: torch.Tensor,
        h: torch.Tensor | None,
        w2: torch.Tensor,
        scores: torch.Tensor,
        expert_offsets: torch.Tensor,
        gather_indices: torch.Tensor,
        scatter_indices: torch.Tensor,
        reverse_indices: torch.Tensor,
        token_offsets: torch.Tensor,
        top_k: int,
        activation: GatedActivation,
    ) -> torch.Tensor:
        from nuxs_kernels.quack.gemm_interface import gemm

        # The grouped GEMM writes one D-vector per live route, not per token. Reserve T*K
        # rows so replay can change the live count without reading it back from the GPU.
        y = torch.empty((a.size(0), w2.size(0)), dtype=a.dtype, device=a.device)
        gemm(a, w2.permute(2, 1, 0), out=y, cu_seqlens_m=expert_offsets)
        out = _live_token_reduce(y, scores, reverse_indices, token_offsets, top_k)
        ctx.save_for_backward(h, w2, scores, expert_offsets, gather_indices, scatter_indices)
        ctx.activation = activation
        return out

    @staticmethod
    def backward(ctx: _DownContext, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (dout,) = grad_outputs
        h, w2, scores, expert_offsets, gather_indices, scatter_indices = ctx.saved_tensors
        if h is None:
            raise RuntimeError("Down projection backward requires training-mode preactivations")
        dw2 = torch.empty_like(w2)
        dh = torch.empty_like(h)
        a_prime = torch.empty((gather_indices.size(0), w2.size(1)), dtype=h.dtype, device=h.device)
        # Both CUDA metadata producers map score gradients back using real routes only.
        ds = torch.empty_like(scores)
        live_down_backward_act(
            dout=dout,
            h=h,
            w2=w2,
            dh=dh,
            ds=ds,
            a_prime=a_prime,
            topk_scores=scores,
            expert_frequency_offset=expert_offsets,
            x_gather_idx=gather_indices,
            s_scatter_idx=scatter_indices,
            activation_type=ctx.activation,
        )
        _expert_weight_grad(dout, a_prime, dw2.permute(2, 0, 1), expert_offsets, gather_indices)
        return None, dh, dw2, ds, None, None, None, None, None, None, None
