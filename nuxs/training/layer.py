"""Trainable mixture of experts with a shared null logit and optional shared branch."""

from typing import Literal, Self

import torch
from torch import nn

from ..contract import GatedActivation, MoEOutput, NullExpertConfig, UnsupportedProfileError
from ..initialization import mean_null_row
from ..reference import SharedExpert, gated_experts, route_reference
from ..routing.statistics import router_statistics
from ..weights import expert_bank_shape, validate_shared_gate
from .fused import prepare_fused_backend

type _Backend = Literal["fused", "reference"]


class MoE(nn.Module):
    """Route tokens to zero or more real gated experts, with an optional shared branch.

    Supplied nn.Parameters retain identity; ordinary tensors become owned parameters.
    Construction prepares the requested backend. Moving the module afterward requires
    constructing a new prepared layer; there is no implicit backend/device fallback.
    """

    expert_bias: torch.Tensor | None

    def __init__(
        self,
        config: NullExpertConfig,
        up: torch.Tensor,
        down: torch.Tensor,
        router_weight: torch.Tensor,
        *,
        backend: _Backend = "fused",
        shared_expert: nn.Module | None = None,
        shared_gate: nn.Linear | None = None,
        expert_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        e, d, _ = expert_bank_shape(up, down)
        if e != config.num_real_experts or router_weight.shape != (e + 1, d):
            raise UnsupportedProfileError("router must be [E+1,D] and expert count must match config")
        if router_weight.device != up.device or router_weight.dtype != up.dtype or not router_weight.is_contiguous():
            raise UnsupportedProfileError("router and expert banks must share dtype/device; router must be contiguous")
        if config.uses_expert_bias != (expert_bias is not None):
            raise UnsupportedProfileError("uses_expert_bias must match the supplied [E] selection bias")
        if expert_bias is not None and (
            expert_bias.shape != (e,) or expert_bias.device != up.device or not expert_bias.is_floating_point()
        ):
            raise UnsupportedProfileError("expert selection bias must be a floating [E] tensor on the bank device")
        mode = config.shared_expert_mode
        if (mode == "absent") != (shared_expert is None):
            raise UnsupportedProfileError("shared_expert must be supplied exactly when shared mode is additive")
        if (mode == "sigmoid_gated_additive") != (shared_gate is not None):
            raise UnsupportedProfileError("shared_gate is required only for sigmoid-gated additive mode")
        if shared_gate is not None:
            validate_shared_gate(shared_gate, up)
            if isinstance(shared_expert, SharedExpert) and shared_expert.gate is not None:
                raise UnsupportedProfileError("Supply the shared gate on SharedExpert or MoE, not both")
        match backend:
            case "fused":
                self.native_backend = prepare_fused_backend(up, down, config=config)
            case "reference":
                self.native_backend = None
            case _:
                raise UnsupportedProfileError("backend must be 'fused' or explicit 'reference'")
        self.config = config
        self.backend_name = backend
        self.up = up if isinstance(up, nn.Parameter) else nn.Parameter(up)
        self.down = down if isinstance(down, nn.Parameter) else nn.Parameter(down)
        self.router_weight = router_weight if isinstance(router_weight, nn.Parameter) else nn.Parameter(router_weight)
        self.register_buffer("expert_bias", expert_bias)
        self.shared_expert = shared_expert
        self.shared_gate = shared_gate

    @classmethod
    def from_pretrained(
        cls,
        up: torch.Tensor,
        down: torch.Tensor,
        router_weight: torch.Tensor,
        *,
        top_k: int,
        num_null_slots: int,
        null_row: torch.Tensor | None = None,
        route_scale: float = 1.0,
        activation: GatedActivation = "swiglu",
        shared_expert: nn.Module | None = None,
        shared_gate: nn.Linear | None = None,
        backend: _Backend = "fused",
    ) -> Self:
        """Wrap one pretrained softmax layer: natural `up[E,2F,D]` (gate then value), `down[E,D,F]`, router `[E,D]`.

        E comes from the banks; the shared mode from which modules are supplied. The router gains one null
        row (`mean_null_row` by default, or the caller's calibrated `[1,D]` cast to the router dtype/device)
        in a new `[E+1,D]` parameter, so build the optimizer afterward. The layer reuses bank storage
        and keeps supplied `nn.Parameter` objects and shared modules. It does not cast the banks or
        make them contiguous. `backend="fused"` never falls back to reference.
        """
        e, d, _ = expert_bank_shape(up, down)
        if router_weight.shape != (e, d):
            raise UnsupportedProfileError(
                "from_pretrained takes the real [E,D] router; pass [E+1,D] routers to MoE(config, ...)"
            )
        if shared_gate is not None and shared_expert is None:
            raise UnsupportedProfileError("shared_gate requires shared_expert")
        if null_row is None:
            null_row = mean_null_row(router_weight)
        elif null_row.shape != (1, d) or not null_row.is_floating_point() or not torch.isfinite(null_row).all():
            raise UnsupportedProfileError("null_row must be a finite floating [1,D] row")
        if shared_expert is None:
            mode = "absent"
        else:
            mode = "ungated_additive" if shared_gate is None else "sigmoid_gated_additive"
        config = NullExpertConfig(
            e, num_null_slots, top_k, route_scale=route_scale, shared_expert_mode=mode, activation=activation
        )
        with torch.no_grad():
            router = torch.cat((router_weight, null_row.to(router_weight)))
        return cls(
            config,
            up,
            down,
            router,
            backend=backend,
            shared_expert=shared_expert,
            shared_gate=shared_gate,
        )

    def forward(self, x: torch.Tensor, *, collect_router_statistics: bool = False) -> MoEOutput:
        """Combine routed and optional shared outputs, optionally returning routing statistics."""
        if self.native_backend is None:
            config = self.config
            if x.ndim != 2 or x.shape[1] != self.up.shape[2] or x.device != self.up.device or x.dtype != self.up.dtype:
                raise UnsupportedProfileError("input must be [T,D] with the expert-bank dtype and device")
            logits = torch.nn.functional.linear(x, self.router_weight)
            # Share one promoted physical-logit node so task and auxiliary VJPs
            # merge in FP32 before crossing the BF16 projection boundary.
            if logits.dtype != torch.float64:
                logits = logits.float()
            routes = route_reference(logits, config, self.expert_bias)
            out = gated_experts(x, self.up, self.down, routes, config.num_real_experts, activation=config.activation)
            statistics = router_statistics(logits, routes, config) if collect_router_statistics else None
        else:
            out, statistics = self.native_backend.route_and_project(
                x, self.up, self.down, self.router_weight, collect_router_statistics=collect_router_statistics
            )
        if self.shared_expert is not None:
            shared = self.shared_expert(x)
            if shared.shape != x.shape:
                raise UnsupportedProfileError("shared_expert must return [T,D]")
            if self.shared_gate is not None:
                shared = shared * torch.sigmoid(self.shared_gate(x).float()).to(shared.dtype)
            out = out + shared
        return MoEOutput(out, statistics)
