"""Supplied-tensor null rows. Calibration is an explicit offline CPU operation."""

import ctypes
import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NotRequired, TypedDict

import torch
from torch import Tensor

from .contract import NullExpertConfig
from .reference import route_reference


def _require_finite_matrix(value: Tensor, name: str) -> None:
    if value.ndim != 2 or min(value.shape) == 0 or not value.is_floating_point():
        raise ValueError(f"{name} must be a nonempty floating matrix")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def mean_null_row(real_router_weight: Tensor) -> Tensor:
    """FP32 mean, [1,D], on the supplied weight device."""
    _require_finite_matrix(real_router_weight, "real_router_weight")
    return real_router_weight.float().mean(0, keepdim=True)


def quantile_null_row(real_router_weight: Tensor, quantile: float = 0.5) -> Tensor:
    """Coordinatewise FP32 quantile with linear interpolation, [1,D]."""
    _require_finite_matrix(real_router_weight, "real_router_weight")
    if not math.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError("quantile must be finite in [0,1]")
    return torch.quantile(real_router_weight.float(), quantile, dim=0, keepdim=True, interpolation="linear")


def scaled_min_null_row(real_router_weight: Tensor, scale: float) -> Tensor:
    """One scalar times the coordinate minimum; negative scale reverses signs."""
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    return quantile_null_row(real_router_weight, 0) * scale


def _hash_blocks(value: Tensor) -> Iterator[Tensor]:
    if value.device.type == "cpu" and value.is_contiguous() and not value.is_neg() and not value.is_conj():
        yield value
    elif value.nbytes <= 1 << 20:
        yield value.to("cpu", memory_format=torch.contiguous_format, copy=True)
    else:
        # Split the outermost varying dimension to preserve row order with bounded staging memory.
        dim = next(i for i, size in enumerate(value.shape) if size > 1)
        for part in value.chunk(2, dim=dim):
            yield from _hash_blocks(part)


def tensor_hash(value: Tensor) -> str:
    """Hash shape, dtype and contiguous original bytes (not a file serialization)."""
    digest = hashlib.sha256(f"{tuple(value.shape)}:{value.dtype}:".encode())
    for block in _hash_blocks(value.detach()):
        if block.nbytes:
            address = block.data_ptr()
            if not address:
                raise ValueError("hashing requires tensor storage")
            # Borrow only this view's byte span while block keeps the CPU storage alive.
            digest.update((ctypes.c_ubyte * block.nbytes).from_address(address))
    return digest.hexdigest()


def _require_midpoint_target(config: NullExpertConfig, target_real_routes: int) -> None:
    lower = max(1, config.top_k - config.num_null_slots)
    upper = min(config.top_k, config.num_real_experts)
    if type(target_real_routes) is not int or not lower <= target_real_routes < upper:
        raise ValueError(f"target_real_routes must be an integer satisfying {lower} <= target_real_routes < {upper}")
    if config.uses_expert_bias:
        raise ValueError("midpoint calibration does not support expert bias")


@dataclass(frozen=True)
class _Midpoints:
    real_routes: int
    target: Tensor
    high: Tensor
    low: Tensor


def _midpoints(real_logits: Tensor, real_routes: int) -> _Midpoints:
    sorted_logits = real_logits.sort(dim=-1, descending=True).values
    # Keep only the two neighboring columns alive during the solve and report.
    high, low = sorted_logits[:, real_routes - 1 : real_routes + 1].clone().unbind(1)
    target = (high + low) / 2
    if not torch.isfinite(target).all():
        raise ValueError("FP32 midpoint targets overflowed")
    return _Midpoints(real_routes, target, high, low)


class CalibrationStatistics(TypedDict):
    """JSON fields for offline route statistics and optional midpoint measurements."""

    tokens: int
    real_routes_histogram: list[int]
    mean_real_routes: float
    minimum_real_routes: int
    maximum_real_routes: int
    router_arithmetic: str
    activations_sha256: str
    target_real_routes: NotRequired[int]
    residual_rmse: NotRequired[float]
    residual_max_abs: NotRequired[float]
    minimum_margin: NotRequired[float]
    mean_margin: NotRequired[float]
    nonpositive_margin_tokens: NotRequired[int]
    target_route_fraction: NotRequired[float]


class _InputDtypes(TypedDict):
    weights: str
    fit: str
    check: NotRequired[str]


class CalibrationReport(TypedDict):
    """JSON evidence for the fitted row and optional held-out activations."""

    solver: str
    rank: int
    singular_values: list[float]
    fit_shape: list[int]
    weight_shape: list[int]
    input_dtypes: _InputDtypes
    logit_dtype: str
    solve_dtype: str
    row_dtype: str
    weights_sha256: str
    null_row_sha256: str
    fit: CalibrationStatistics
    check_shape: NotRequired[list[int]]
    check: NotRequired[CalibrationStatistics]


@dataclass(frozen=True)
class CalibrationResult:
    """Return the fitted null logit row and its calibration evidence."""

    null_row: Tensor
    report: CalibrationReport


def route_statistics(
    real_router_weight: Tensor,
    null_row: Tensor,
    activations: Tensor,
    config: NullExpertConfig,
    *,
    target_real_routes: int | None = None,
) -> CalibrationStatistics:
    """Offline route histogram and, optionally, midpoint residual/margin statistics."""
    _require_finite_matrix(real_router_weight, "real_router_weight")
    _require_finite_matrix(activations, "activations")
    _require_finite_matrix(null_row, "null_row")
    if real_router_weight.shape != (config.num_real_experts, activations.shape[1]) or null_row.shape != (
        1,
        activations.shape[1],
    ):
        raise ValueError("router/activation/config dimensions disagree")
    if config.uses_expert_bias:
        raise ValueError("statistics require an unbiased router")
    x = activations.detach().cpu().float()
    real = x @ real_router_weight.detach().cpu().float().T
    if not torch.isfinite(real).all():
        raise ValueError("FP32 statistics logits overflowed")
    midpoints = None
    if target_real_routes is not None:
        _require_midpoint_target(config, target_real_routes)
        midpoints = _midpoints(real, target_real_routes)
    null = x @ null_row.detach().cpu().float().T
    return _statistics_from_logits(real, null, activations, config, midpoints)


def _statistics_from_logits(
    real: Tensor, null: Tensor, activations: Tensor, config: NullExpertConfig, midpoints: _Midpoints | None
) -> CalibrationStatistics:
    if not torch.isfinite(null).all():
        raise ValueError("FP32 statistics logits overflowed")
    routes = route_reference(torch.cat((real, null), -1), config)
    counts = (routes.expert_ids < config.num_real_experts).sum(-1)
    result = CalibrationStatistics(
        tokens=activations.shape[0],
        real_routes_histogram=torch.bincount(counts, minlength=config.top_k + 1).tolist(),
        mean_real_routes=counts.float().mean().item(),
        minimum_real_routes=int(counts.min().item()),
        maximum_real_routes=int(counts.max().item()),
        router_arithmetic="CPU FP32 matmul and reference selection",
        activations_sha256=tensor_hash(activations),
    )
    if midpoints is not None:
        null = null.squeeze(1)
        residual = null - midpoints.target
        margin = torch.minimum(midpoints.high - null, null - midpoints.low)
        result.update(
            target_real_routes=midpoints.real_routes,
            residual_rmse=residual.square().mean().sqrt().item(),
            residual_max_abs=residual.abs().max().item(),
            minimum_margin=margin.min().item(),
            mean_margin=margin.mean().item(),
            nonpositive_margin_tokens=int((margin <= 0).sum().item()),
            target_route_fraction=(counts == midpoints.real_routes).float().mean().item(),
        )
    return result


def fit_calibrated_null_row(
    real_router_weight: Tensor,
    fit_activations: Tensor,
    config: NullExpertConfig,
    target_real_routes: int,
    *,
    check_activations: Tensor | None = None,
) -> CalibrationResult:
    """Compute logits and targets in FP32, then fit the null row on the CPU with FP64 least squares (gelsd).

    Returns a CPU FP32 [1,D] row, never ridge or a rank-deficient minimum-norm row.
    Fit/check disjointness is the caller's responsibility for supplied tensors.
    """
    _require_finite_matrix(real_router_weight, "real_router_weight")
    _require_finite_matrix(fit_activations, "fit_activations")
    _require_midpoint_target(config, target_real_routes)
    e, d = real_router_weight.shape
    if e != config.num_real_experts or fit_activations.shape[1] != d:
        raise ValueError("router/activation/config dimensions disagree")
    if fit_activations.shape[0] < d:
        raise ValueError("fit requires at least D activation rows")
    x = fit_activations.detach().cpu().float()
    weights = real_router_weight.detach().cpu().float()
    real = x @ weights.T
    if not torch.isfinite(real).all():
        raise ValueError("FP32 router logits overflowed")
    midpoints = _midpoints(real, target_real_routes)
    solution = torch.linalg.lstsq(x.double(), midpoints.target[:, None].double(), driver="gelsd")
    rank = int(solution.rank.item())
    if rank != d:
        raise ValueError("fit activations must have full column rank")
    null_row = solution.solution.T.float()
    if not torch.isfinite(null_row).all():
        raise ValueError("fit produced a nonfinite FP32 row")
    report = CalibrationReport(
        solver="gelsd",
        rank=rank,
        singular_values=solution.singular_values.tolist(),
        fit_shape=list(fit_activations.shape),
        weight_shape=list(real_router_weight.shape),
        input_dtypes=_InputDtypes(weights=str(real_router_weight.dtype), fit=str(fit_activations.dtype)),
        logit_dtype="torch.float32",
        solve_dtype="torch.float64",
        row_dtype="torch.float32",
        weights_sha256=tensor_hash(real_router_weight),
        null_row_sha256=tensor_hash(null_row),
        fit=_statistics_from_logits(real, x @ null_row.T, fit_activations, config, midpoints),
    )
    if check_activations is not None:
        report["check_shape"] = list(check_activations.shape)
        report["input_dtypes"]["check"] = str(check_activations.dtype)
        report["check"] = route_statistics(
            real_router_weight, null_row, check_activations, config, target_real_routes=target_real_routes
        )
    return CalibrationResult(null_row, report)
