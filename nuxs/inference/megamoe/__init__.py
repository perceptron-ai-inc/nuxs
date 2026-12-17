"""Tensor, topology and ownership contracts for DeepSeek's SM90 MegaMoE.

The pinned DeepGEMM (MIT) build specializes routed gates in the SM90 L1 epilogue.
Importing this module loads neither DeepGEMM nor vLLM and creates no groups.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from threading import RLock

import torch
import torch.nn.functional as F

from ...contract import ExecutionRoutes, LogicalRoutes, NullExpertConfig, UnsupportedProfileError
from ...weights import expert_bank_shape

DEEPGEMM_COMMIT = "572557e7ae9ad5331b81a1c250f141fba2c57962"
GATED_SM90_HEADER_SHA256 = "3917c19b68b8a12123df084dbb13fdc97e83732cc173e90e1c9b4d4b35d0dbc2"
_SM90_MAX_TOP_K = 32


@dataclass(frozen=True, slots=True)
class MegaMoESpec:
    """Define the expert geometry and per-rank workspace capacity."""

    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    max_tokens_per_rank: int
    ep_size: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise UnsupportedProfileError(f"{name} must be a positive integer")
        if self.ep_size not in (1, 2, 8) or self.num_experts % self.ep_size:
            raise UnsupportedProfileError("whole experts require EP1/2/8 and E % EP == 0")
        if self.top_k > _SM90_MAX_TOP_K or self.hidden_size % 256 or self.intermediate_size % 128:
            raise UnsupportedProfileError(f"SM90 requires K <= {_SM90_MAX_TOP_K}, H % 256 == 0 and I % 128 == 0")

    @property
    def local_experts(self) -> int:
        """Return the number of whole experts stored on each EP rank."""
        return self.num_experts // self.ep_size

    @property
    def token_capacity(self) -> int:
        """Round the per-rank row limit up to the native 128-row alignment."""
        return (self.max_tokens_per_rank + 127) // 128 * 128

    def expert_ids(self, rank: int) -> range:
        """Return the contiguous global expert IDs owned by an EP rank."""
        if type(rank) is not int or not 0 <= rank < self.ep_size:
            raise ValueError("rank is outside the expert group")
        return range(rank * self.local_experts, (rank + 1) * self.local_experts)

    def validate_config(self, config: NullExpertConfig) -> None:
        """Check the real expert count and routing width against the native geometry."""
        if (config.num_real_experts, config.top_k) != (self.num_experts, self.top_k):
            raise UnsupportedProfileError("routing configuration and native geometry disagree")


class RowLimit(IntEnum):
    """Select the supported model row cap for workspace construction."""

    DEFAULT_16K = 16384
    BENCHMARK_32K = 32768


@dataclass(frozen=True, slots=True)
class WholeExpertTP8Profile:
    """Dedicated synthetic tensor profile; this is not generic TP8 admission."""

    name: str
    num_layers: int
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    shared_intermediate_size: int

    def __post_init__(self) -> None:
        if type(self.name) is not str or any(
            type(getattr(self, name)) is not int for name in self.__dataclass_fields__ if name != "name"
        ):
            raise UnsupportedProfileError("TP8 profile dimensions must be exact integers")
        allowed = {
            ("35B", 40, 256, 8, 2048, 512, 512),
            ("397B", 60, 512, 10, 4096, 1024, 1024),
        }
        if tuple(getattr(self, name) for name in self.__dataclass_fields__) not in allowed:
            raise UnsupportedProfileError("TP8 admits only the explicit 35B and 397B tensor profiles")

    def spec(self, max_model_rows: int, row_limit: RowLimit = RowLimit.DEFAULT_16K) -> MegaMoESpec:
        """Build an EP8 spec for the padded row share under the selected row cap."""
        if not isinstance(row_limit, RowLimit):
            raise TypeError("32K requires the explicit benchmark row policy")
        if type(max_model_rows) is not int or not 1 <= max_model_rows <= row_limit:
            raise UnsupportedProfileError("model row capacity exceeds the explicit TP8 row policy")
        rows = TPRowPlan(max_model_rows, 0, 8).rows_per_rank
        return MegaMoESpec(self.num_experts, self.top_k, self.hidden_size, self.intermediate_size, rows, 8)

    def validate_config(self, config: NullExpertConfig) -> None:
        """Enforce the dedicated TP8 routing and shared-expert policy."""
        if (
            config.num_real_experts != self.num_experts
            or config.top_k != self.top_k
            or config.num_null_slots != self.num_experts
            or config.score_function != "softmax"
            or config.route_scale != 1.0
            or config.uses_expert_bias
            or config.shared_expert_mode != "sigmoid_gated_additive"
        ):
            raise UnsupportedProfileError(
                "dedicated TP8 requires E=M, softmax, scale 1, no router bias and a gated shared branch"
            )


TP8_35B = WholeExpertTP8Profile("35B", 40, 256, 8, 2048, 512, 512)
TP8_397B = WholeExpertTP8Profile("397B", 60, 512, 10, 4096, 1024, 1024)


@dataclass(frozen=True, slots=True)
class MegaMoETopology:
    """Describe the borrowed TP, DP and EP groups and optional dedicated TP8 profile."""

    tp_size: int
    dp_size: int
    ep_size: int
    tp8_profile: WholeExpertTP8Profile | None = None

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.tp_size, self.dp_size, self.ep_size)):
            raise UnsupportedProfileError("parallel sizes must be positive integers")
        generic = self.tp_size == 1 and self.ep_size == self.dp_size and self.ep_size in (1, 2, 8)
        hybrid = (self.tp_size, self.dp_size, self.ep_size) == (2, 1, 2)
        dedicated = (self.tp_size, self.dp_size, self.ep_size) == (8, 1, 8) and isinstance(
            self.tp8_profile, WholeExpertTP8Profile
        )
        if not (generic or hybrid or dedicated) or (self.tp8_profile is not None and not dedicated):
            raise UnsupportedProfileError("use TP1/DP=EP1,2,8; hybrid TP2/DP1/EP2; or explicit whole-expert TP8")

    def validate_spec(self, spec: MegaMoESpec, max_model_rows: int) -> None:
        """Check EP membership size, per-rank capacity and any fixed TP8 geometry."""
        if spec.ep_size != self.ep_size:
            raise UnsupportedProfileError("topology and expert group size disagree")
        required = max_model_rows if self.tp_size == 1 else TPRowPlan(max_model_rows, 0, self.tp_size).rows_per_rank
        if required > spec.max_tokens_per_rank:
            raise UnsupportedProfileError("owned-row capacity exceeds native workspace capacity")
        if self.tp8_profile is not None:
            p = self.tp8_profile
            if (spec.num_experts, spec.top_k, spec.hidden_size, spec.intermediate_size) != (
                p.num_experts,
                p.top_k,
                p.hidden_size,
                p.intermediate_size,
            ):
                raise UnsupportedProfileError("TP8 workspace does not match its dedicated tensor profile")


@dataclass(frozen=True, slots=True)
class TPRowPlan:
    """Partition model rows across ranks and map padded rows back to live tokens."""

    num_tokens: int
    rank: int
    world_size: int = 2

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.num_tokens, self.rank, self.world_size)):
            raise TypeError("row-plan dimensions must be integers")
        if self.num_tokens < 0 or self.world_size not in (2, 8) or not 0 <= self.rank < self.world_size:
            raise ValueError("row ownership requires nonnegative rows and TP2 or explicit TP8 ranks")

    @property
    def rows_per_rank(self) -> int:
        """Return the uniform padded capacity, including one row for an empty batch."""
        return max(1, (self.num_tokens + self.world_size - 1) // self.world_size)

    @property
    def start(self) -> int:
        """Return the first model row owned by this rank, clipped to the batch end."""
        return min(self.num_tokens, self.rank * self.rows_per_rank)

    @property
    def stop(self) -> int:
        """Return the exclusive end of this rank's unpadded model rows."""
        return min(self.num_tokens, (self.rank + 1) * self.rows_per_rank)

    @property
    def valid_rows(self) -> int:
        """Count live rows on this rank, excluding null padding."""
        return self.stop - self.start


def stage_owned_rows(
    hidden: torch.Tensor,
    routes: LogicalRoutes | ExecutionRoutes,
    plan: TPRowPlan,
    *,
    num_experts: int,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, LogicalRoutes | ExecutionRoutes]:
    """Stage equal capacities with null padding into contiguous, disjoint outputs."""
    if hidden.ndim != 2 or hidden.shape[0] != plan.num_tokens:
        raise ValueError("hidden input and row plan disagree")
    if routes.weights.shape[0] != plan.num_tokens:
        raise ValueError("routes must align with the original rows")
    shapes = ((plan.rows_per_rank, hidden.shape[1]), (plan.rows_per_rank, routes.weights.shape[1]))
    if out is None:
        owned = hidden.new_empty(shapes[0])
        ids = routes.expert_ids.new_empty(shapes[1])
        scores = routes.weights.new_empty(shapes[1])
    else:
        owned, ids, scores = out
        for target, source, shape in (
            (owned, hidden, shapes[0]),
            (ids, routes.expert_ids, shapes[1]),
            (scores, routes.weights, shapes[1]),
        ):
            dtype_matches = target.dtype == source.dtype or (
                target is ids and target.dtype == torch.int64 and source.dtype == torch.int32
            )
            if target.shape != shape or not dtype_matches or target.device != source.device:
                raise ValueError(
                    f"expected staging shape {shape} on {source.device} with dtype {source.dtype}; "
                    "int32 IDs may also use int64 storage"
                )
            if not target.is_contiguous():
                raise ValueError("staging outputs must be contiguous")
        # Use each view's bounding span, not its entire backing allocation.
        occupied = []
        for tensor, is_output in (
            (hidden, False),
            (routes.expert_ids, False),
            (routes.weights, False),
            (owned, True),
            (ids, True),
            (scores, True),
        ):
            elements = tensor.numel()
            begin = tensor.data_ptr() if elements else 0
            if not begin:
                continue  # Empty or metadata-only tensors occupy no bytes.
            if not tensor.is_contiguous():
                axes = zip(tensor.shape, tensor.stride(), strict=True)
                elements = 1 + sum((size - 1) * stride for size, stride in axes)
            end = begin + elements * tensor.element_size()
            device = tensor.device
            if is_output and any(device == dev and lo < end and begin < hi for dev, lo, hi in occupied):
                raise ValueError("staging output byte spans must not overlap inputs or each other")
            occupied.append((device, begin, end))
    # The copies overwrite every live row. Only the tail can retain data from the last batch.
    start, stop = plan.start, plan.stop
    live = stop - start
    if live < plan.rows_per_rank:
        owned[live:].zero_()
        ids[live:].fill_(num_experts if isinstance(routes, LogicalRoutes) else -1)
        scores[live:].zero_()
    owned[:live].copy_(hidden[start:stop])
    ids[:live].copy_(routes.expert_ids[start:stop])
    scores[:live].copy_(routes.weights[start:stop])
    return owned, type(routes)(scores, ids)


def route_values_valid(routes: LogicalRoutes | ExecutionRoutes, num_experts: int, num_null_slots: int) -> torch.Tensor:
    """Device scalar, suitable for a capture-safe asynchronous assertion."""
    ids, scores = routes.expert_ids, routes.weights
    if scores.dtype != torch.float32:
        raise TypeError("route scores must be FP32")
    real = (ids >= 0) & (ids < num_experts)
    ordered = torch.sort(torch.where(real, ids, num_experts), dim=-1).values
    duplicate = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] < num_experts)
    lower, upper = (0, num_experts + num_null_slots) if isinstance(routes, LogicalRoutes) else (-1, num_experts)
    return (
        torch.isfinite(scores).all()
        & ((ids >= lower) & (ids < upper)).all()
        & (~duplicate).all()
        & ((scores == 0) | real).all()
    )


type _WeightPairs = tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(slots=True)
class NaturalWeights:
    """Consumed one layer at a time; no full-model shadow expert bank is retained."""

    gate_up: torch.Tensor | None
    gate_up_scales: torch.Tensor | None
    down: torch.Tensor | None
    down_scales: torch.Tensor | None

    def pairs(self, spec: MegaMoESpec) -> _WeightPairs:
        """Validate and borrow the natural gate/up and down banks with their block scales."""
        up, down = self.gate_up, self.down
        up_scales, down_scales = self.gate_up_scales, self.down_scales
        if not (
            isinstance(up, torch.Tensor)
            and isinstance(down, torch.Tensor)
            and isinstance(up_scales, torch.Tensor)
            and isinstance(down_scales, torch.Tensor)
        ):
            raise RuntimeError("natural expert weights are absent or already consumed")  # noqa: TRY004 - lifecycle
        shape = expert_bank_shape(up, down)
        if shape != (spec.local_experts, spec.hidden_size, spec.intermediate_size):
            raise UnsupportedProfileError("natural expert geometry does not match the prepared MegaMoE spec")
        if up.dtype != torch.float8_e4m3fn or not up.is_contiguous() or not down.is_contiguous():
            raise UnsupportedProfileError("MegaMoE requires contiguous natural E4M3fn expert banks")
        shape.validate_block128_scales(up.device, up_scales, down_scales)
        return (up, up_scales), (down, down_scales)

    def retire(self) -> weakref.ReferenceType[torch.Tensor]:
        """Release all source tensors and return a weak reference to the original gate/up bank."""
        if self.gate_up is None:
            raise RuntimeError("natural weights already consumed")
        original = weakref.ref(self.gate_up)
        self.gate_up = self.gate_up_scales = self.down = self.down_scales = None
        return original


class SharedLayout(StrEnum):
    """Specify whether shared weights are replicated or split across TP ranks."""

    REPLICATED = "replicated"
    TP_SHARDED = "tp_sharded"


@dataclass(frozen=True, slots=True)
class SharedExpertWeights:
    """Hold the optional shared branch weights resident on one rank."""

    gate_up: torch.Tensor
    down: torch.Tensor
    gate: torch.Tensor | None = None

    def validate(self, hidden_size: int, intermediate_size: int, device: torch.device, mode: str) -> None:
        """Check the local BF16 matrices and optional sigmoid gate against the shared branch."""
        for tensor, shape in (
            (self.gate_up, (2 * intermediate_size, hidden_size)),
            (self.down, (hidden_size, intermediate_size)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != device
                or not tensor.is_contiguous()
            ):
                raise UnsupportedProfileError("shared branch requires contiguous BF16 gate/up and down matrices")
        if mode == "sigmoid_gated_additive":
            if (
                self.gate is None
                or self.gate.shape != (1, hidden_size)
                or self.gate.dtype != torch.bfloat16
                or self.gate.device != device
            ):
                raise UnsupportedProfileError("gated shared branch requires a BF16 [1,H] gate")
        elif mode != "ungated_additive" or self.gate is not None:
            raise UnsupportedProfileError("shared tensors disagree with shared-expert mode")

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Compute this rank's shared SwiGLU contribution before any TP reduction."""
        gate, up = F.linear(hidden, self.gate_up).chunk(2, dim=-1)
        output = F.linear(F.silu(gate) * up, self.down)
        return output if self.gate is None else output * torch.sigmoid(F.linear(hidden, self.gate))


class WorkspaceState(StrEnum):
    """Ownership states of a symmetric workspace."""

    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    POISONED = "poisoned"


class WorkspaceLifetime:
    """CPU-testable ownership state; unknown native failure permanently quarantines memory."""

    def __init__(self) -> None:
        self._lock = RLock()
        self.state = WorkspaceState.OPEN
        self.owner: object | None = None
        self.layers: set[object] = set()
        self.graphs: dict[object, tuple[torch.Tensor, LogicalRoutes | ExecutionRoutes]] = {}

    def _open(self) -> None:
        if self.state is not WorkspaceState.OPEN:
            raise RuntimeError(f"workspace is {self.state}")

    def attach_layer(self, layer: object) -> None:
        """Register a loaded layer before execution or graph capture begins."""
        with self._lock:
            self._open()
            if self.owner is not None or self.graphs:
                raise RuntimeError("load all layers before execution/capture")
            self.layers.add(layer)

    def detach_layer(self, layer: object) -> None:
        """Unregister a layer once execution has drained and all graphs have closed."""
        with self._lock:
            self._open()
            if self.owner is not None or self.graphs:
                raise RuntimeError("clear all captured graphs and drain execution before closing layers")
            self.layers.remove(layer)

    def acquire(self, owner: object) -> None:
        """Reserve the open workspace for one exclusive execution or replay."""
        with self._lock:
            self._open()
            if self.owner is not None:
                raise RuntimeError("shared symmetric workspace does not admit concurrent execution")
            self.owner = owner

    def release(self, owner: object) -> None:
        """End the current owner's reservation, even after a native failure."""
        with self._lock:
            if self.owner is not owner:
                raise RuntimeError("workspace release has the wrong owner")
            self.owner = None

    def retain_graph(self, graph: object, hidden: torch.Tensor, routes: LogicalRoutes | ExecutionRoutes) -> None:
        """Pin the graph and its input storage before capture, including on failure."""
        with self._lock:
            self._open()
            if self.owner is not None:
                raise RuntimeError("cannot capture during another execution")
            self.graphs[graph] = (hidden, routes)

    def release_graph(self, graph: object) -> None:
        """Unpin a graph and its inputs when no execution is active."""
        with self._lock:
            if self.owner is not None:
                raise RuntimeError("cannot clear an executing graph")
            del self.graphs[graph]

    def poison(self) -> None:
        """Quarantine the workspace after a failure that may leave native work in flight."""
        with self._lock:
            self.state = WorkspaceState.POISONED

    def begin_close(self) -> bool:
        """Begin teardown of an idle, unreferenced workspace or return False if already closed."""
        with self._lock:
            match self.state:
                case WorkspaceState.CLOSED:
                    return False
                case WorkspaceState.OPEN:
                    if self.owner is not None or self.layers or self.graphs:
                        raise RuntimeError("close graphs, then layers, before symmetric memory")
                    self.state = WorkspaceState.CLOSING
                    return True
                case WorkspaceState.CLOSING | WorkspaceState.POISONED:
                    raise RuntimeError(f"workspace is {self.state}")

    def finish_close(self) -> None:
        """Mark teardown complete after the native allocation has been released."""
        with self._lock:
            if self.state is not WorkspaceState.CLOSING:
                raise RuntimeError("workspace close has not begun")
            self.state = WorkspaceState.CLOSED
