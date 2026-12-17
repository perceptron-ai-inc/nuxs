"""Literal logical-slot oracle; deliberately not an optimized execution backend."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .contract import ExecutionRoutes, GatedActivation, LogicalRoutes, NullExpertConfig
from .weights import expert_bank_shape, validate_shared_gate


def _validate_logits(logits: Tensor, config: NullExpertConfig, expert_bias: Tensor | None = None):
    if logits.ndim != 2 or logits.shape[1] != config.num_real_experts + 1 or not logits.is_floating_point():
        raise ValueError("logits must be floating [T,E+1]")
    if config.uses_expert_bias != (expert_bias is not None):
        raise ValueError("expert_bias presence must match uses_expert_bias")
    if expert_bias is not None and (
        expert_bias.shape != (config.num_real_experts,)
        or expert_bias.device != logits.device
        or not expert_bias.is_floating_point()
    ):
        raise ValueError("expert_bias must be floating [E] on the logits device")


def _work(logits: Tensor) -> Tensor:
    return logits if logits.dtype == torch.float64 else logits.float()


def _logical_logits(logits: Tensor, config: NullExpertConfig) -> Tensor:
    return torch.cat((logits[:, : config.num_real_experts], logits[:, -1:].expand(-1, config.num_null_slots)), dim=-1)


def _selected_weights(logits: Tensor, ids: Tensor, config: NullExpertConfig) -> Tensor:
    real = (ids >= 0) & (ids < config.num_real_experts)
    selected = _work(logits).gather(1, ids.clamp(0, config.num_real_experts).long())
    if config.score_function == "softmax":
        selected = selected.masked_fill(~real, -torch.inf)
        maximum = selected.max(dim=1, keepdim=True).values
        maximum = torch.where(real.any(dim=1, keepdim=True), maximum, 0)
        scores = torch.where(real, (selected - maximum).exp(), 0)
    else:
        scores = torch.where(real, selected.sigmoid(), 0)
    mass = scores.sum(dim=1, keepdim=True)
    normalized = scores / torch.where(mass > 0, mass, 1)
    singleton = (real.sum(dim=1, keepdim=True) == 1) & (mass > 0)
    normalized = torch.where(singleton, real.to(normalized.dtype), normalized)
    return normalized * config.route_scale


def route_reference(logits: Tensor, config: NullExpertConfig, expert_bias: Tensor | None = None) -> LogicalRoutes:
    """Expand M logical nulls, stable-sort, and normalize selected unbiased real scores.

    Expert bias changes selection only and is defined on real experts only.
    Finite logits/bias are a caller precondition (no device-to-host validation).
    """
    _validate_logits(logits, config, expert_bias)
    logical = _logical_logits(_work(logits), config)
    scores = (
        (logical.softmax(-1) if expert_bias is not None else logical)
        if config.score_function == "softmax"
        else logical.sigmoid()
    )
    if expert_bias is not None:
        scores = torch.cat(
            (scores[:, : config.num_real_experts] + expert_bias, scores[:, config.num_real_experts :]), dim=-1
        )
    ids = scores.argsort(dim=-1, descending=True, stable=True)[:, : config.top_k].contiguous()
    return LogicalRoutes(_selected_weights(logits, ids, config), ids)


def gated_activation(gate: Tensor, value: Tensor, activation: GatedActivation) -> Tensor:
    """Apply a routed expert's gate, rounding the gate and product to the input dtype."""
    x = _work(gate)
    if activation == "swiglu":
        activated = F.silu(x)
    elif activation == "swiglu_oai":
        activated = x * torch.sigmoid(1.702 * x)
        value = _work(value) + 1
    elif activation in ("swiglu-tanh", "swiglu_oai-tanh"):
        half = x * 0.5
        if activation == "swiglu_oai-tanh":
            activated = half + half * torch.tanh(1.702 * half)
            value = _work(value) + 1
        else:
            activated = half + half * torch.tanh(half)
    elif activation == "reglu":
        activated = F.relu(x)
    elif activation == "geglu":
        activated = F.gelu(x, approximate="tanh")
    elif activation == "glu":
        activated = torch.sigmoid(x)
    else:
        raise ValueError(f"unsupported activation {activation!r}")
    return (activated.to(gate.dtype) * value).to(gate.dtype)


def _gated_expert(x: Tensor, up: Tensor, down: Tensor, activation: GatedActivation) -> Tensor:
    gate, value = F.linear(x, up).chunk(2, dim=-1)
    return F.linear(gated_activation(gate, value, activation), down)


class SharedExpert(torch.nn.Module):
    """A dense expert applied to every token, optionally weighted by a learned sigmoid gate.

    Supply the stacked gate/value weights ``up[2F,D]`` and ``down[D,F]``. An
    optional ``Linear(D, 1, bias=False)`` gate maps each token to one logit.
    """

    def __init__(
        self,
        up: Tensor,
        down: Tensor,
        *,
        activation: GatedActivation = "swiglu",
        gate: torch.nn.Linear | None = None,
    ) -> None:
        super().__init__()
        expert_bank_shape(up.unsqueeze(0), down.unsqueeze(0))
        if gate is not None:
            validate_shared_gate(gate, up)
        self.up = up if isinstance(up, torch.nn.Parameter) else torch.nn.Parameter(up)
        self.down = down if isinstance(down, torch.nn.Parameter) else torch.nn.Parameter(down)
        self.activation = activation
        self.gate = gate

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate the shared branch without selecting or normalizing routes."""
        output = _gated_expert(x, self.up, self.down, self.activation)
        if self.gate is None:
            return output
        return output * _work(self.gate(x)).sigmoid().to(output.dtype)


def gated_experts(
    x: Tensor,
    up: Tensor,
    down: Tensor,
    routes: LogicalRoutes | ExecutionRoutes,
    num_real_experts: int,
    *,
    activation: GatedActivation = "swiglu",
) -> Tensor:
    """Explicit route loop. up stores [gate;value]; no shared branch is implicit.

    GEMMs return x.dtype. The gate is evaluated in FP32 then rounded to x.dtype;
    its product with value is rounded again, followed by the down GEMM. Route
    weighting and route reduction are FP32 (FP64 for a FP64 oracle), then cast.
    This defines BF16 reference behavior, not bitwise native-kernel equivalence.
    """
    if x.ndim != 2 or up.ndim != 3 or down.ndim != 3:
        raise ValueError("expected x[T,D], up[E,2F,D], down[E,D,F]")
    e, twice_f, d = up.shape
    if e != num_real_experts or twice_f % 2 or down.shape != (e, d, twice_f // 2) or x.shape[1] != d:
        raise ValueError("expert dimensions disagree")
    if x.dtype != up.dtype or x.dtype != down.dtype or x.device != up.device or x.device != down.device:
        raise ValueError("expert tensors must share device and floating dtype")
    if not x.is_floating_point() or routes.weights.shape[0] != x.shape[0] or routes.weights.device != x.device:
        raise ValueError("invalid activation/routes")
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    # Keep all-null/empty-expert gradients defined, including entire unused banks.
    zero = x[:0].sum() + up[:0].sum() + down[:0].sum() + routes.weights[:0].sum()
    output = torch.zeros(x.shape, device=x.device, dtype=work_dtype) + zero.to(work_dtype)
    for expert in range(e):
        token, slot = torch.where(routes.expert_ids == expert)
        expert_output = _gated_expert(x[token], up[expert], down[expert], activation)
        weighted = expert_output.to(work_dtype) * routes.weights[token, slot, None].to(work_dtype)
        output = output.index_add(0, token, weighted)
    return output.to(x.dtype)
