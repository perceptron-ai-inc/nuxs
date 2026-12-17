"""Optional Triton selector and task VJP for logical routes."""

import torch
import triton
import triton.language as tl

from ..contract import NullExpertConfig


@triton.jit
def _select_kernel(
    L,
    BIAS,
    W,
    IDS,
    T: tl.constexpr,  # noqa: ARG001 - preserve the native launch signature
    E: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    SIGMOID: tl.constexpr,
    BIASED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    BS: tl.constexpr,
    BE: tl.constexpr,
    BK: tl.constexpr,
):
    token = tl.program_id(0)
    ex = tl.arange(0, BE)
    rr = tl.arange(0, BK)
    real = tl.load(L + token * S0 + ex * S1, ex < E, other=-float("inf")).to(tl.float32)
    null = tl.load(L + token * S0 + E * S1).to(tl.float32)
    if SIGMOID:
        candidates = tl.sigmoid(real)
        null_score = tl.sigmoid(null)
    elif BIASED:
        maximum = tl.maximum(tl.max(real, 0), null)
        denom = tl.sum(tl.exp(real - maximum), 0) + M * tl.exp(null - maximum)
        candidates = tl.exp(real - maximum) / denom
        null_score = tl.exp(null - maximum) / denom
    else:
        candidates = real
        null_score = null
    if BIASED:
        candidates += tl.load(BIAS + ex * BS, ex < E, other=0).to(tl.float32)
    available = ex < E
    null_count = 0
    selected_ids = tl.full([BK], E, tl.int32)
    selected_logits = tl.full([BK], -float("inf"), tl.float32)
    for pick in range(K):
        best = tl.max(tl.where(available, candidates, -float("inf")), 0)
        best_id = tl.min(tl.where(available & (candidates == best), ex, 2147483647), 0)
        choose_real = (best_id < E) & ((null_count >= M) | (best >= null_score))
        winner = tl.where(choose_real, best_id, E + null_count)
        value = tl.sum(tl.where(ex == best_id, real, 0.0), 0)
        selected_ids = tl.where(rr == pick, winner, selected_ids)
        selected_logits = tl.where(rr == pick, tl.where(choose_real, value, -float("inf")), selected_logits)
        available = available & (~choose_real | (ex != best_id))
        null_count += (~choose_real).to(tl.int32)
    valid = (rr < K) & (selected_ids < E)
    if SIGMOID:
        scores = tl.where(valid, tl.sigmoid(selected_logits), 0.0)
    else:
        maximum = tl.max(tl.where(valid, selected_logits, -float("inf")), 0)
        maximum = tl.where(tl.sum(valid.to(tl.int32), 0) > 0, maximum, 0.0)
        scores = tl.where(valid, tl.exp(selected_logits - maximum), 0.0)
    mass = tl.sum(scores, 0)
    weights = scores / tl.where(mass > 0, mass, 1.0) * SCALE
    tl.store(W + token * K + rr, weights, rr < K)
    tl.store(IDS + token * K + rr, selected_ids, rr < K)


@triton.jit
def _select_vjp_kernel(
    G,
    L,
    W,
    IDS,
    DL,
    E: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    SIGMOID: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    BE: tl.constexpr,
    BK: tl.constexpr,
):
    token = tl.program_id(0)
    ex = tl.arange(0, BE)
    rr = tl.arange(0, BK)
    ids = tl.load(IDS + token * K + rr, rr < K, other=E)
    valid = (rr < K) & (ids >= 0) & (ids < E)
    result = tl.full([BE], 0.0, tl.float32)
    # Singleton cancellation avoids reading task gradients altogether. In
    # particular, poisoned null/suffix storage cannot contaminate this branch.
    if tl.sum(valid.to(tl.int32), 0) > 1 and SCALE != 0:
        weights = tl.load(W + token * K + rr, valid, other=0.0) / SCALE
        grad = tl.load(G + token * G0 + rr * G1, valid, other=0.0).to(tl.float32)
        dot = tl.sum(tl.where(valid, weights * grad, 0.0), 0)
        vjp = weights * (grad - dot) * SCALE
        if SIGMOID:
            logits = tl.load(L + token * S0 + ids * S1, valid, other=0.0).to(tl.float32)
            vjp *= 1.0 - tl.sigmoid(logits)
        for slot in range(K):
            eid = tl.sum(tl.where(rr == slot, ids, 0), 0)
            value = tl.sum(tl.where((rr == slot) & valid, vjp, 0.0), 0)
            result += tl.where(ex == eid, value, 0.0)
    tl.store(DL + token * (E + 1) + ex, result, ex < E)
    tl.store(DL + token * (E + 1) + E, 0.0)


def select(
    logits: torch.Tensor, config: NullExpertConfig, bias: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    t, _ = logits.shape
    e, k = config.num_real_experts, config.top_k
    weights = torch.empty((t, k), dtype=torch.float32, device=logits.device)
    ids = torch.empty((t, k), dtype=torch.int32, device=logits.device)
    if t:
        _select_kernel[(t,)](
            logits,
            bias if bias is not None else logits,
            weights,
            ids,
            t,
            e,
            config.num_null_slots,
            k,
            config.route_scale,
            config.score_function == "sigmoid",
            bias is not None,
            *logits.stride(),
            bias.stride(0) if bias is not None else 1,
            triton.next_power_of_2(e),
            triton.next_power_of_2(k),
        )
    return weights, ids


def select_vjp(
    grad: torch.Tensor, logits: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, config: NullExpertConfig
) -> torch.Tensor:
    result = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
    if logits.shape[0]:
        _select_vjp_kernel[(logits.shape[0],)](
            grad,
            logits,
            weights,
            ids,
            result,
            config.num_real_experts,
            config.top_k,
            config.route_scale,
            config.score_function == "sigmoid",
            *logits.stride(),
            *grad.stride(),
            triton.next_power_of_2(config.num_real_experts),
            triton.next_power_of_2(config.top_k),
        )
    return result
