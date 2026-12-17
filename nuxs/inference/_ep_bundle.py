"""Tensor-only rank bundle shared by the standalone EP layer runners."""

from dataclasses import InitVar, dataclass
from pathlib import Path

import torch

from ..weights import ExpertBankShape

# The EP examples replay one fixed model geometry. Only the real expert banks
# are sharded; every rank gets all real logits plus one collapsed null logit.
NUM_EXPERTS = 256
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 512
TOP_K = 8
NULL_SLOTS = 16
MANAGED_RANKS = 2

# Bound each replay file to 16 requests of at most 128 tokens each. These are
# runner limits, not restrictions on the number of routes a kernel can process.
MAX_REQUESTS = 16
MAX_ROWS_PER_REQUEST = 128

_BF16_KEYS = frozenset({"up", "down", "x", "logits"})
_FP8_KEYS = _BF16_KEYS | {"up_scales", "down_scales"}


@dataclass(frozen=True, slots=True)
class RankBundle:
    """Validated CPU tensors for one rank of the standalone EP layer."""

    world: InitVar[int]
    fp8: InitVar[bool]
    up: torch.Tensor
    down: torch.Tensor
    x: torch.Tensor
    logits: torch.Tensor
    up_scales: torch.Tensor | None = None
    down_scales: torch.Tensor | None = None

    def __post_init__(self, world: int, fp8: bool) -> None:
        if world < 1 or NUM_EXPERTS % world:
            raise ValueError(f"world must evenly divide {NUM_EXPERTS} real experts")
        experts = NUM_EXPERTS // world
        weight_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
        if not fp8 and (self.up_scales is not None or self.down_scales is not None):
            raise ValueError("BF16 rank bundles do not use block scales")
        x = self.x
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 3
            or not 1 <= x.shape[0] <= MAX_REQUESTS
            or not 1 <= x.shape[1] <= MAX_ROWS_PER_REQUEST
        ):
            raise ValueError(
                f"x must have shape [1..{MAX_REQUESTS} requests,1..{MAX_ROWS_PER_REQUEST} rows,{HIDDEN_SIZE}]"
            )
        expected: list[tuple[str, torch.Tensor | None, tuple[int, ...], torch.dtype]] = [
            ("up", self.up, (experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE), weight_dtype),
            ("down", self.down, (experts, HIDDEN_SIZE, INTERMEDIATE_SIZE), weight_dtype),
            ("x", x, (*x.shape[:2], HIDDEN_SIZE), torch.bfloat16),
            ("logits", self.logits, (*x.shape[:2], NUM_EXPERTS + 1), torch.float32),
        ]
        if fp8:
            shape = ExpertBankShape(experts, HIDDEN_SIZE, INTERMEDIATE_SIZE)
            up_scales, down_scales = shape.block128_scale_shapes()
            expected += [
                ("up_scales", self.up_scales, up_scales, torch.float32),
                ("down_scales", self.down_scales, down_scales, torch.float32),
            ]
        for name, value, shape, dtype in expected:
            if (
                not isinstance(value, torch.Tensor)
                or value.device.type != "cpu"
                or value.layout is not torch.strided
                or not value.is_contiguous()
                or value.shape != shape
                or value.dtype is not dtype
            ):
                raise ValueError(f"{name} must be a contiguous CPU {dtype} tensor of shape {shape}")
        if not x.isfinite().all() or not self.logits.isfinite().all():
            raise ValueError("Request bundle contains nonfinite inputs")
        for scale in (self.up_scales, self.down_scales):
            if scale is not None and not (scale.isfinite() & (scale > 0)).all():
                raise ValueError("FP8 block scales must be positive and finite")


def load_rank_bundle(path: str | Path, world: int, *, fp8: bool) -> RankBundle:
    # Memory-map the large expert banks; accept only the exact tensor schema.
    tensors = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    keys = _FP8_KEYS if fp8 else _BF16_KEYS
    if not isinstance(tensors, dict) or tensors.keys() != keys:
        raise ValueError(f"Expected exactly these tensors: {', '.join(sorted(keys))}")
    return RankBundle(world, fp8, **tensors)
