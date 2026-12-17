import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from bench_paired import (
    EXECUTION_BOUNDARY,
    FRESH_JIT,
    GRAPH_BOUNDARY,
    LAYER_BOUNDARY,
    checkout_source_pins,
    runtime_receipt,
    summarize,
    validate_source_pins,
)
from bench_presets import PRESETS, PresetKind, make_plan
from runner import _pair_worker

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "benchmarks" / "runner.py"


def plan_and_records(device="cpu"):
    plan = {
        "starts": 2,
        "seeds": [42, 2026, 55555],
        "rounds": 2,
        "device": device,
        "candidate": "bench_layer:torch_reference",
        "estimator": "arm_median",
        "regression_budget_pct": 100,
        "max_start_spread_pct": 0,
    }
    starts = []
    for start in range(2):
        records = []
        for seed in plan["seeds"]:
            # Make the slower round favor the candidate so the two estimators disagree.
            for round_index, (off, on) in enumerate(((1.0, 2.0), (100.0, 50.0))):
                for arm, value in (("baseline", off), ("candidate", on)):
                    records.append(
                        {
                            "start": start,
                            "seed": seed,
                            "round": round_index,
                            "arm": arm,
                            "order_index": (0 if arm == "baseline" else 1) ^ ((round_index + start) % 2),
                            "host_ms": value,
                            "gpu_ms": value if device == "cuda" else None,
                        }
                    )
        starts.append(
            {
                "start": start,
                "status": "measured",
                "records": records,
                "admissions": [{"seed": seed, "passed": True} for seed in plan["seeds"]],
            }
        )
    return plan, starts


def test_original_estimator_conventions_not_interchangeable():
    plan, starts = plan_and_records()
    arm = summarize(plan, starts)
    assert arm["candidate_over_baseline"] == pytest.approx(26 / 50.5)
    plan["estimator"] = "paired_ratio"
    paired = summarize(plan, starts)
    assert paired["candidate_over_baseline"] == pytest.approx(1.25)
    assert paired["candidate_over_baseline"] != arm["candidate_over_baseline"]
    assert not paired["passed"]  # CPU measurements cannot qualify native hardware.


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing-start", "worker-start coverage mismatch"),
        ("duplicate-window", "Duplicate/invalid timing window"),
        ("wrong-order", "Unbalanced measurement order"),
        ("missing-admission", "Numerical admission coverage mismatch"),
        ("nonfinite", "Nonpositive/nonfinite retained timing"),
    ],
)
def test_plausible_schedule_errors_fail(failure, message):
    plan, starts = plan_and_records()
    if failure == "missing-start":
        starts.pop()
    elif failure == "duplicate-window":
        starts[0]["records"].append(starts[0]["records"][0])
    elif failure == "wrong-order":
        starts[0]["records"][0]["order_index"] ^= 1
    elif failure == "missing-admission":
        starts[0]["admissions"].pop()
    else:
        starts[0]["records"][0]["host_ms"] = float("nan")
    with pytest.raises(ValueError, match=message):
        summarize(plan, starts)


def test_unavailable_numerical_rejection_and_noisy_runs_never_pass():
    plan, starts = plan_and_records("cuda")
    starts[0]["status"] = "blocked"
    assert not summarize(plan, starts)["passed"]
    plan, starts = plan_and_records("cuda")
    for row in starts[1]["records"]:
        if row["arm"] == "candidate":
            row["gpu_ms"] *= 2
    result = summarize(plan, starts)
    assert result["status"] == "invalid-noisy"
    assert not result["passed"]


def test_start_estimates_use_the_predeclared_campaign_estimator():
    plan, starts = plan_and_records()
    assert summarize(plan, starts)["start_ratios"] == pytest.approx([26 / 50.5, 26 / 50.5])
    plan["estimator"] = "paired_ratio"
    assert summarize(plan, starts)["start_ratios"] == pytest.approx([1.25, 1.25])


def test_admission_seed_identity_is_not_just_a_count():
    plan, starts = plan_and_records()
    starts[0]["admissions"][1]["seed"] = starts[0]["admissions"][0]["seed"]
    with pytest.raises(ValueError, match="Numerical admission coverage mismatch"):
        summarize(plan, starts)


def test_graph_result_cannot_qualify_on_eager_admission_alone():
    plan, starts = plan_and_records("cuda")
    # Eager correctness cannot rule out replaying stale output or accumulating old gradients.
    plan["timer_boundary"] = GRAPH_BOUNDARY
    with pytest.raises(ValueError, match="graph replay admission"):
        summarize(plan, starts)


def test_imported_package_source_must_match_explicit_pin():
    pins = checkout_source_pins(ROOT)
    pins["nuxs/reference.py"] = "wrong"
    with pytest.raises(ValueError, match="imported standalone package differs from source pins"):
        validate_source_pins(pins, ROOT)


def test_checkout_benchmark_helper_must_match_explicit_pin():
    pins = checkout_source_pins(ROOT)
    helper = "benchmarks/bench_layer.py"
    pins[helper] = "wrong"
    with pytest.raises(ValueError, match=f"Source pin mismatch: {helper}"):
        validate_source_pins(pins, ROOT)
    del pins[helper]
    with pytest.raises(ValueError, match=f"must pin benchmark sources: {helper}"):
        validate_source_pins(pins, ROOT)


@pytest.mark.parametrize("name", ["setup_native.py", "nuxs/patches/quack/overlay/quack/copy_utils.py"])
def test_native_build_inputs_cannot_be_changed_or_omitted(name):
    pins = checkout_source_pins(ROOT)
    pins[name] = "wrong"
    with pytest.raises(ValueError, match="Source pin mismatch"):
        validate_source_pins(pins, ROOT)
    del pins[name]
    with pytest.raises(ValueError, match="must pin benchmark sources"):
        validate_source_pins(pins, ROOT)


def test_worker_rejects_changed_execution_settings(monkeypatch):
    plan, _ = plan_and_records()
    monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)
    plan.update(
        baseline="bench_layer:torch_reference",
        source_pins=checkout_source_pins(ROOT),
        profile={"T": 4},
        warmup=1,
        replays=1,
        gate="bf16",
        runtime=runtime_receipt("cpu"),
        timer_boundary=EXECUTION_BOUNDARY,
        jit_policy=FRESH_JIT,
    )
    # Launch blocking changes host timings without changing either arm's source.
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    with pytest.raises(ValueError, match="Runtime differs"):
        _pair_worker(plan, 0)


@pytest.mark.parametrize("boundary", [LAYER_BOUNDARY, EXECUTION_BOUNDARY])
def test_paired_workers_run_the_plan_hashed_in_the_receipt(tmp_path, monkeypatch, boundary):
    plan, _ = plan_and_records()
    plan_path = tmp_path / "plan.json"
    factory_source = tmp_path / "external_arm.py"
    # The first worker replaces the file. Later workers must still use the bytes in the report.
    factory_source.write_text(
        "from pathlib import Path\n"
        "from bench_layer import torch_reference\n\n"
        "def arm(profile, device):\n"
        f"    Path({str(plan_path)!r}).write_text('superseded')\n"
        "    return torch_reference(profile, device)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    plan.update(
        baseline="external_arm:arm",
        source_pins=checkout_source_pins(ROOT)
        | {factory_source.resolve().as_posix(): hashlib.sha256(factory_source.read_bytes()).hexdigest()},
        profile={"T": 4},
        warmup=1,
        replays=1,
        gate="bf16",
        runtime=runtime_receipt("cpu"),
        timer_boundary=boundary,
        jit_policy=FRESH_JIT,
    )
    plan_bytes = (json.dumps(plan, indent=2) + "\n").encode()
    plan_path.write_bytes(plan_bytes)
    receipt = tmp_path / "receipt.json"
    process = subprocess.run(
        [sys.executable, str(RUNNER), "paired", "--plan", str(plan_path), "--output", str(receipt), "--timeout", "60"],
        capture_output=True,
        text=True,
        check=False,
        timeout=150,
    )
    assert receipt.exists(), process.stderr
    report = json.loads(receipt.read_text())
    assert process.returncode == 2  # A CPU comparison may be measured but never qualifies.
    assert plan_path.read_text() == "superseded"
    assert report["plan_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
    assert report["comparison"]["check"] == "performance"
    assert [start["status"] for start in report["comparison"]["starts"]] == ["measured", "measured"]


@pytest.mark.cuda
@pytest.mark.performance
@pytest.mark.skipif(os.getenv("NULL_EXPERT_RUN_PERFORMANCE") != "1", reason="requires an idle GPU")
@pytest.mark.parametrize("preset", [name for name, spec in PRESETS.items() if spec.kind != PresetKind.COMBINE])
def test_native_performance_budget(tmp_path, preset):
    plan = tmp_path / "plan.json"
    settings = make_plan(preset, runtime=runtime_receipt("cuda"), device="cuda", root=ROOT)
    plan.write_text(json.dumps(settings, allow_nan=False))
    receipt = tmp_path / "report.json"
    process = subprocess.run(
        [sys.executable, str(RUNNER), "paired", "--plan", plan, "--output", str(receipt)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, f"{process.stdout}\n{process.stderr}\nSee {receipt}"
    assert json.loads(receipt.read_text())["comparison"]["passed"]
