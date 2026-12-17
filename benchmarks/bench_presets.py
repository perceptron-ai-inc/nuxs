"""Build the declared plans for the native benchmark presets."""

from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path

from bench_combine import CombineProfile
from bench_gates import Gate
from bench_layer import ExpertPlacement, LayerProfile, RoutePattern
from bench_paired import (
    COMBINE_FACTORIES,
    DEFAULT_JIT,
    EXECUTION_BOUNDARY,
    FRESH_JIT,
    GRAPH_BOUNDARY,
    KERNEL_BOUNDARY,
    LAYER_BOUNDARY,
    TRAINING_FACTORIES,
    checkout_source_pins,
)


class PresetKind(StrEnum):
    """Select fused training, local inference precision, or the combine microbenchmark."""

    FUSED = "fused"
    BF16 = "bf16"
    FP8 = "fp8"
    COMBINE = "combine"


@dataclass(frozen=True)
class Preset:
    """Native comparison kind and fixture token count."""

    kind: PresetKind
    tokens: int


PRESETS: dict[str, Preset] = {
    "fused-train": Preset(PresetKind.FUSED, 4096),
    "bf16-decode": Preset(PresetKind.BF16, 8),
    "bf16-prefill": Preset(PresetKind.BF16, 129),
    "bf16-long-prefill": Preset(PresetKind.BF16, 4096),
    "fp8-decode": Preset(PresetKind.FP8, 8),
    "fp8-prefill": Preset(PresetKind.FP8, 4096),
    "gated-combine": Preset(PresetKind.COMBINE, 129),
}
NATIVE_PROFILE = LayerProfile(D=2048, F=512, E=32, M=32, K=8, max_resident_bytes=8 * 2**30)


def make_plan(
    name: str,
    *,
    runtime: dict,
    device: str,
    root: Path,
    route: RoutePattern | None = None,
    timing: str | None = None,
    tokens: int | None = None,
    forward_only: bool = False,
    placement: ExpertPlacement = ExpertPlacement.HOT,
    fresh_jit: bool = False,
) -> dict:
    preset = PRESETS[name]
    if runtime["compute_capability"] != [9, 0] or not device.startswith("cuda"):
        raise ValueError("Native benchmark presets require an SM90 CUDA device")
    kind = preset.kind
    training_preset = kind == PresetKind.FUSED
    if route is None:
        route = RoutePattern.HALF_REAL if training_preset else RoutePattern.MIXED
    route, placement = RoutePattern(route), ExpertPlacement(placement)
    if not training_preset and (tokens is not None or forward_only or timing == "cuda-graph"):
        raise ValueError("Token overrides, forward-only and CUDA graph replay require a training preset")
    combine = kind == PresetKind.COMBINE
    if combine:
        if timing is not None:
            raise ValueError("Gated combine has a fixed kernel boundary")
        boundary = KERNEL_BOUNDARY
        if route != RoutePattern.MIXED or placement != ExpertPlacement.HOT:
            raise ValueError("Gated combine has no routing or expert-placement axis")
        baseline, candidate = COMBINE_FACTORIES
        profile = asdict(CombineProfile(D=NATIVE_PROFILE.D, T=preset.tokens))
    else:
        boundaries = {
            "end-to-end": LAYER_BOUNDARY,
            "execution-only": EXECUTION_BOUNDARY,
            "cuda-graph": GRAPH_BOUNDARY,
        }
        if timing is None:
            timing = "cuda-graph" if training_preset else "end-to-end"
        if timing not in boundaries:
            raise ValueError("Unknown layer timing boundary")
        boundary = boundaries[timing]
        if training_preset:
            baseline, candidate = TRAINING_FACTORIES
        else:
            baseline = f"bench_local_control:{kind}_control"
            candidate = f"bench_layer:local_{kind}"
        layer = replace(
            NATIVE_PROFILE,
            T=preset.tokens if tokens is None else tokens,
            training=training_preset and not forward_only,
            fp8=kind == PresetKind.FP8,
            route=route,
            expert_placement=placement,
        )
        layer.validate()
        profile = asdict(layer)
    return dict(
        preset=name,
        baseline=baseline,
        candidate=candidate,
        source_pins=checkout_source_pins(root),
        profile=profile,
        device=device,
        starts=2,
        seeds=[42, 2026, 55555],
        warmup=20,
        rounds=24,
        replays=5,
        estimator="arm_median",
        gate=Gate.FP8 if kind == PresetKind.FP8 else Gate.BF16,
        regression_budget_pct=5.0,
        max_start_spread_pct=20.0,
        runtime=runtime,
        timer_boundary=boundary,
        jit_policy=FRESH_JIT if fresh_jit else DEFAULT_JIT,
    )
