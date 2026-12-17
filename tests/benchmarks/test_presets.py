from pathlib import Path

import pytest
import torch
from bench_gates import Gate
from bench_layer import LayerArm
from bench_paired import KERNEL_BOUNDARY, validate_plan
from bench_presets import make_plan
from runner import _admit_training

from nuxs import route_reference


def test_spread_fixture_moves_real_routes_without_changing_active_count():
    seen = []
    for placement in ("hot", "spread"):
        arm = LayerArm(
            {"E": 8, "M": 8, "K": 4, "T": 8, "route": "half_real", "expert_placement": placement},
            "torch-reference",
            "cpu",
        )
        # Count actual selections, not the synthetic controls that were meant to produce them.
        routes = route_reference(torch.nn.functional.linear(arm.x, arm.router).float(), arm.config)
        live = routes.expert_ids < 8
        assert torch.equal(live.sum(1), torch.full((8,), 2))
        seen.append(set(routes.expert_ids[live].tolist()))
    assert seen == [{0, 1}, set(range(8))]


def test_kernel_boundary_cannot_label_a_complete_layer_as_a_microbenchmark():
    runtime = {"torch": "2.13.0+cu130", "cuda": "13.0", "gpu_name": "H100", "compute_capability": [9, 0]}
    root = Path(__file__).resolve().parents[2]
    plan = make_plan("gated-combine", runtime=runtime, device="cuda", root=root)
    assert plan["seeds"] == [42, 2026, 55555]
    assert plan["timer_boundary"] == KERNEL_BOUNDARY
    validate_plan(plan)
    # A full-layer time must never appear under the preallocated kernel label.
    plan["candidate"] = "bench_layer:local_bf16"
    with pytest.raises(ValueError, match="kernel factories"):
        validate_plan(plan)


def test_training_admission_checks_gradients_against_each_workload():
    arms = {
        name: LayerArm({"T": 4, "training": True, "route": route}, "torch-reference", "cpu")
        for name, route in (("baseline", "all_real"), ("candidate", "half_real"))
    }
    observed = {name: arm.run() for name, arm in arms.items()}
    assert not torch.equal(observed["baseline"]["output"], observed["candidate"]["output"])
    assert _admit_training(arms, observed, Gate.BF16, {})["passed"]

    # The two workloads legitimately differ; swapping one gradient isolates a wrong-workload result.
    observed["candidate"]["gradient:up"] = observed["baseline"]["gradient:up"]
    decision = _admit_training(arms, observed, Gate.BF16, {})
    assert not decision["passed"]
    assert not decision["vs_reference"]["candidate"]["fields"]["gradient:up"]["passed"]
