import hashlib
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nuxs import (
    NullExpertConfig,
    fit_calibrated_null_row,
    mean_null_row,
    quantile_null_row,
    route_statistics,
    scaled_min_null_row,
)
from nuxs.initialization import tensor_hash


def test_mean_quantile_scaled_min_compute_in_fp32():
    weights = torch.tensor([[1.0, -3.0], [3.0, -1.0], [8.0, 4.0]], dtype=torch.bfloat16)
    torch.testing.assert_close(mean_null_row(weights), torch.tensor([[4.0, 0.0]]))
    torch.testing.assert_close(quantile_null_row(weights, 0.25), torch.tensor([[2.0, -2.0]]))
    torch.testing.assert_close(quantile_null_row(weights), torch.tensor([[3.0, -1.0]]))
    torch.testing.assert_close(scaled_min_null_row(weights, 0.5), torch.tensor([[0.5, -1.5]]))
    torch.testing.assert_close(scaled_min_null_row(weights, -2), torch.tensor([[-2.0, 6.0]]))
    assert mean_null_row(weights).dtype == torch.float32
    # Coordinatewise ordering of rows does not order x@row when x has mixed signs.
    x = torch.tensor([[1.0, -4.0]])
    assert (x @ quantile_null_row(weights, 0).T).item() > (x @ quantile_null_row(weights, 1).T).item()


@pytest.mark.parametrize("quantile", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_quantiles(quantile):
    with pytest.raises(ValueError, match="quantile must be finite"):
        quantile_null_row(torch.ones(2, 3), quantile)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (torch.empty(0, 3), "nonempty floating matrix"),
        (torch.ones(3), "nonempty floating matrix"),
        (torch.ones(2, 3, dtype=torch.int64), "nonempty floating matrix"),
        (torch.tensor([[float("inf")]]), "only finite values"),
        (torch.tensor([[float("nan")]]), "only finite values"),
    ],
)
def test_invalid_supplied_weight_matrices(weights, message):
    with pytest.raises(ValueError, match=message):
        mean_null_row(weights)


def test_full_rank_calibration_exact_midpoints_and_disjoint_check_report():
    weights = torch.tensor([[4.0, 2.0], [2.0, 0.0], [-4.0, -2.0]], dtype=torch.bfloat16)
    # Positive quadrant fixes real ordering, making the midpoint exactly linear.
    fit = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    check = torch.tensor([[3.0, 1.0], [1.0, 3.0]])
    config = NullExpertConfig(3, 4, 3)
    result = fit_calibrated_null_row(weights, fit, config, 1, check_activations=check)
    torch.testing.assert_close(result.null_row, torch.tensor([[3.0, 1.0]]), rtol=1e-6, atol=1e-6)
    assert result.null_row.dtype == torch.float32
    assert result.null_row.device.type == "cpu"
    assert result.report["rank"] == 2
    assert result.report["solver"] == "gelsd"
    assert result.report["fit"]["target_route_fraction"] == 1
    assert result.report["check"]["target_route_fraction"] == 1
    assert result.report["fit"]["residual_rmse"] < 1e-5
    assert result.report["fit"]["activations_sha256"] != result.report["check"]["activations_sha256"]
    assert sum(result.report["fit"]["real_routes_histogram"]) == 4
    assert result.report["input_dtypes"]["weights"] == "torch.bfloat16"


def test_gelsd_rank_detection_retains_small_feature_directions():
    # The second direction is small, not redundant. An FP32 rank threshold would discard it.
    x = torch.tensor([[1.0, 0.0], [0.0, 1e-7], [1.0, 1e-7], [2.0, 2e-7]])
    weights = torch.tensor([[4.0, 2.0], [2.0, 0.0], [-4.0, -2.0]])
    result = fit_calibrated_null_row(weights, x, NullExpertConfig(3, 3, 3), 1)
    assert result.report["rank"] == 2
    assert torch.isfinite(result.null_row).all()


@pytest.mark.parametrize("target", [-1, 0, 3, 4, 1.5])
def test_calibration_rejects_impossible_and_endpoint_targets(target):
    with pytest.raises(ValueError, match="target_real_routes"):
        fit_calibrated_null_row(torch.randn(3, 2), torch.eye(2), NullExpertConfig(3, 3, 3), target)


def test_calibration_rejects_null_capacity_impossible_target():
    # With just one null slot, a top-four selection must include at least three real experts.
    with pytest.raises(ValueError, match="target_real_routes must be an integer"):
        fit_calibrated_null_row(torch.randn(4, 2), torch.eye(2), NullExpertConfig(4, 1, 4), 2)


@pytest.mark.parametrize(("target", "midpoint"), [(2, 6.5), (3, 5.5)])
def test_calibration_accepts_positive_lower_bound_and_last_valid_target(target, midpoint):
    weights = torch.arange(8.0, 0.0, -1.0)[:, None]
    result = fit_calibrated_null_row(weights, torch.ones(1, 1), NullExpertConfig(8, 2, 4), target)
    assert result.null_row.item() == midpoint
    assert result.report["fit"]["real_routes_histogram"][target] == 1


@pytest.mark.parametrize(
    ("x", "message"),
    [
        (torch.ones(4, 2), "full column rank"),
        (torch.ones(1, 2), "at least D activation rows"),
        (torch.ones(3, 3), "dimensions disagree"),
        (torch.tensor([[1.0, 0.0], [0.0, float("nan")]]), "only finite values"),
    ],
)
def test_calibration_rejects_rank_sample_shape_and_nonfinite_errors(x, message):
    with pytest.raises(ValueError, match=message):
        fit_calibrated_null_row(torch.randn(3, 2), x, NullExpertConfig(3, 3, 3), 1)


def test_calibration_rejects_bias_profile_and_nonfinite_weights():
    with pytest.raises(ValueError, match="does not support expert bias"):
        fit_calibrated_null_row(torch.randn(3, 2), torch.eye(2), NullExpertConfig(3, 3, 3, uses_expert_bias=True), 1)
    with pytest.raises(ValueError, match="real_router_weight must contain only finite values"):
        fit_calibrated_null_row(torch.full((3, 2), float("nan")), torch.eye(2), NullExpertConfig(3, 3, 3), 1)


def test_report_hashes_bind_dtype_shape_and_values():
    weights = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    assert tensor_hash(weights) == tensor_hash(weights.clone())
    assert tensor_hash(weights) != tensor_hash(weights.double())
    assert tensor_hash(weights) != tensor_hash(weights.reshape(2, 3))
    config = NullExpertConfig(3, 2, 2)
    stats = route_statistics(weights, torch.zeros(1, 2), torch.eye(2), config)
    assert stats["tokens"] == 2
    assert sum(stats["real_routes_histogram"]) == 2


def test_statistics_hashes_contiguous_column_with_nonunit_last_stride():
    # A singleton dimension may have a nonunit stride. Hash the view, not the surrounding storage.
    activations = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])[:, 1:4].T
    weights = torch.tensor([[3.0], [2.0], [1.0]])
    stats = route_statistics(weights, torch.zeros(1, 1), activations, NullExpertConfig(3, 2, 2))
    expected = hashlib.sha256(b"(3, 1):torch.float32:" + struct.pack("=3f", 1, 2, 3))
    assert stats["activations_sha256"] == expected.hexdigest()


def test_hash_streams_noncontiguous_bfloat16_in_logical_order():
    values = torch.tensor([0, 1, -2, 3], dtype=torch.bfloat16)[1:, None].expand(3, 200_000)
    assert tensor_hash(values) == tensor_hash(values.contiguous())


def test_calibration_rejects_fp32_logit_and_midpoint_overflow():
    config = NullExpertConfig(3, 3, 3)
    weights = torch.tensor([[3e38], [2e38], [-3e38]])
    with pytest.raises(ValueError, match="FP32 router logits overflowed"):
        fit_calibrated_null_row(weights, torch.tensor([[2.0]]), config, 1)
    with pytest.raises(ValueError, match="FP32 midpoint targets overflowed"):
        fit_calibrated_null_row(weights, torch.tensor([[1.0]]), config, 1)


@pytest.mark.parametrize("occupied", ["row.pt", "row.pt.json", "weights.pt"])
def test_initialize_cli_preserves_existing_files(tmp_path, occupied):
    weights = tmp_path / "weights.pt"
    fit, check = tmp_path / "fit.pt", tmp_path / "check.pt"
    torch.save(torch.arange(16.0).reshape(8, 2), weights)
    torch.save(torch.eye(2), fit)
    torch.save(torch.ones(1, 2), check)
    output = weights if occupied == weights.name else tmp_path / "row.pt"
    if output != weights:
        (tmp_path / occupied).write_bytes(b"previous result")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    script = Path(__file__).resolve().parents[2] / "examples/training_examples.py"
    inputs = ["--weights", weights, "--fit", fit, "--check", check]
    result = subprocess.run(
        [sys.executable, script, "initialize", *inputs, "--output", output],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert occupied in result.stderr
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
