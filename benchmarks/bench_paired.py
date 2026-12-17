"""Shared plan admission and reporting for independently started benchmark pairs."""

import hashlib
import importlib
import inspect
import math
import os
import statistics
from functools import cache
from pathlib import Path

import torch
from bench_gates import Gate

import nuxs
from nuxs.contract import BackendUnavailableError

SOURCE_SUFFIXES = {".py", ".cu", ".cuh", ".cpp", ".h", ".json", ".csv"}
LAYER_BOUNDARY = "eager-completed-layer-including-observation"
EXECUTION_BOUNDARY = "eager-completed-layer-without-observation"
GRAPH_BOUNDARY = "cuda-graph-layer-replay-without-observation"
KERNEL_BOUNDARY = "local-gated-shared-combine-preallocated"
COMBINE_FACTORIES = ("bench_combine:staged", "bench_combine:fused")
TRAINING_FACTORIES = ("bench_layer:fused_all_real", "bench_layer:fused")
DEFAULT_JIT = "external-cold-build-complete-before-warmup"
FRESH_JIT = "fresh-per-start-jit-cache"

# SHA256 over sorted relative path, NUL, file SHA256 and LF for each .py/.so/.json.
# Derived from the locked vLLM Linux x86-64 wheel and the patched QuACK source.
NATIVE_MANIFESTS = {
    "vllm": "24482c85d4854190b9874c47087e3ba798108212080b93268dce846103902e4f",
    "quack": "21862c8033235e1e8b01ad49522bee98e185157bff0a5bdf59953165163765da",
}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@cache
def native_manifest(root: Path) -> tuple[str, dict[str, str]]:
    """Verify installed bytes once per worker, independently of local wheel metadata."""
    manifest = hashlib.sha256()
    binaries = {}
    files = (p for p in root.rglob("*") if p.suffix in {".py", ".so", ".json"} and p.is_file())
    for name in sorted(path.relative_to(root).as_posix() for path in files):
        digest = _sha256(root / name)
        manifest.update(f"{name}\0{digest}\n".encode())
        if name.endswith(".so"):
            binaries[name] = digest
    actual = manifest.hexdigest()
    if actual != NATIVE_MANIFESTS[root.name]:
        raise BackendUnavailableError(f"{root.name} differs from pinned native artifact: {actual}")
    return actual, binaries


def checkout_source_pins(root: Path) -> dict[str, str]:
    package = root / "nuxs"
    pins = {f"nuxs/{name}": digest for name, digest in _package_pins(package).items()}
    pins.update((name, _sha256(root / name)) for name in _checkout_sources(root))
    return pins


def _checkout_sources(root: Path) -> set[str]:
    files = {"setup_native.py", "pyproject.toml", "uv.lock"}
    files.update({"kernels/__init__.py", "kernels/hatch_build.py", "kernels/pyproject.toml"})
    files.update(path.relative_to(root).as_posix() for path in (root / "benchmarks").glob("*.py"))
    patches = root / "nuxs/patches"
    files.update(
        path.relative_to(root).as_posix()
        for path in patches.glob("*/overlay/**/*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    return files


def _package_pins(root):
    pins = {}
    for directory, subdirs, filenames in root.walk():
        if directory == root and "patches" in subdirs:
            subdirs.remove("patches")  # Checkout-only native build inputs are not installed.
        for name in filenames:
            path = directory / name
            if path.suffix in SOURCE_SUFFIXES and path.is_file():
                pins[path.relative_to(root).as_posix()] = _sha256(path)
    return dict(sorted(pins.items()))


def validate_source_pins(pins: dict[str, str], root: Path) -> Path:
    """Check the imported package once, and any additional pinned sources, per worker."""
    package_root = Path(nuxs.__file__).resolve().parent
    if missing := _checkout_sources(root) - pins.keys():
        raise ValueError(f"Comparison must pin benchmark sources: {', '.join(sorted(missing))}")
    package_pins = {
        key.removeprefix("nuxs/"): digest
        for key, digest in pins.items()
        if key.startswith("nuxs/") and not key.startswith("nuxs/patches/")
    }
    if not package_pins or _package_pins(package_root) != package_pins:
        raise ValueError("Actually imported standalone package differs from source pins")
    for name, digest in pins.items():
        if name.startswith("nuxs/") and not name.startswith("nuxs/patches/"):
            continue
        if _sha256(root / name) != digest:
            raise ValueError(f"Source pin mismatch: {name}")
    return package_root


def _validate_timer_boundary(plan):
    pair = plan["baseline"], plan["candidate"]
    boundary = plan["timer_boundary"]
    if boundary == GRAPH_BOUNDARY and (plan["device"] != "cuda" or pair != TRAINING_FACTORIES):
        raise ValueError("CUDA graph replay requires a training benchmark pair on CUDA")
    if pair == COMBINE_FACTORIES:
        if boundary != KERNEL_BOUNDARY:
            raise ValueError("Gated combine requires its fixed kernel boundary")
    elif boundary not in (LAYER_BOUNDARY, EXECUTION_BOUNDARY, GRAPH_BOUNDARY) or set(pair) & set(COMBINE_FACTORIES):
        raise ValueError("Unknown benchmark timing boundary or unrelated kernel factories")


def validate_plan(plan):
    """Reject incomplete custom plans before starting any GPU processes."""
    counts = ("starts", "warmup", "rounds", "replays")
    budgets = ("regression_budget_pct", "max_start_spread_pct")
    required = {
        *counts,
        *budgets,
        "baseline",
        "candidate",
        "source_pins",
        "profile",
        "device",
        "seeds",
        "estimator",
        "gate",
        "runtime",
        "timer_boundary",
        "jit_policy",
    }
    if missing := required - plan.keys():
        raise ValueError(f"Comparison plan is missing: {', '.join(sorted(missing))}")
    if any(not isinstance(plan[k], int) or plan[k] <= 0 for k in counts):
        raise ValueError("Timing counts must be positive integers")
    if plan["starts"] < 2 or len(plan["seeds"]) < 2 or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Need independent starts and distinct seeds, not graph replays")
    if plan["rounds"] % 2:
        raise ValueError("Even balanced rounds required")
    if plan["estimator"] not in {"arm_median", "paired_ratio"}:
        raise ValueError("Unknown estimator")
    Gate(plan["gate"])
    _validate_timer_boundary(plan)
    if plan["jit_policy"] not in {DEFAULT_JIT, FRESH_JIT}:
        raise ValueError("Unknown JIT cache policy")
    if any(not math.isfinite(plan[k]) or plan[k] < 0 for k in budgets):
        raise ValueError("Invalid predeclared regression/noise control")
    if "benchmarks/runner.py" not in plan["source_pins"]:
        raise ValueError("Comparison must pin the benchmark runner source")


def factory(spec, pins, package_root, root):
    module_name, separator, name = spec.partition(":")
    if not separator or not module_name or not name.isidentifier():
        raise ValueError("Use an explicit module:callable factory")
    build = getattr(importlib.import_module(module_name), name)
    path = Path(inspect.getsourcefile(build)).resolve()
    if path.is_relative_to(package_root):
        key = f"nuxs/{path.relative_to(package_root).as_posix()}"
    else:
        key = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    if key not in pins:
        raise ValueError(f"Factory source must appear in source_pins: {key}")
    return build


def runtime_receipt(device):
    cuda = torch.device(device).type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise BackendUnavailableError("CUDA unavailable; native lane blocked")
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if cuda else None,
        "compute_capability": list(torch.cuda.get_device_capability(device)) if cuda else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "CUDA_LAUNCH_BLOCKING",
                "CUDA_MODULE_LOADING",
                "CUDA_DEVICE_MAX_CONNECTIONS",
                "NVIDIA_TF32_OVERRIDE",
                "PYTORCH_ALLOC_CONF",
                "PYTORCH_CUDA_ALLOC_CONF",
                "VLLM_USE_DEEP_GEMM",
                "VLLM_USE_DEEP_GEMM_E8M0",
                "VLLM_BATCH_INVARIANT",
                "VLLM_TUNED_CONFIG_FOLDER",
            )
        },
    }


def _record_timing(plan, start_index, row, timer, seen, by_setting):
    key = (row["start"], row["seed"], row["round"], row["arm"])
    if (
        key in seen
        or row["start"] != start_index
        or row["seed"] not in plan["seeds"]
        or row["arm"] not in {"baseline", "candidate"}
        or not 0 <= row["round"] < plan["rounds"]
    ):
        raise ValueError("Duplicate/invalid timing window")
    if row["order_index"] != ((0 if row["arm"] == "baseline" else 1) ^ ((row["round"] + row["start"]) % 2)):
        raise ValueError("Unbalanced measurement order")
    value = row[timer]
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError("Nonpositive/nonfinite retained timing")
    if not math.isfinite(row["host_ms"]) or row["host_ms"] <= 0:
        raise ValueError("Invalid completed-host-wall timing")
    seen.add(key)
    by_setting.setdefault((row["start"], row["seed"], row["arm"]), []).append(value)


def summarize(plan, starts):
    if len(starts) != plan["starts"] or {s.get("start") for s in starts} != set(range(plan["starts"])):
        raise ValueError("Independent worker-start coverage mismatch")
    if any(s["status"] != "measured" for s in starts):
        return {"status": "blocked-or-rejected", "passed": False, "starts": starts}
    timer = "gpu_ms" if plan["device"].startswith("cuda") else "host_ms"
    by_setting, ratios = {}, []
    seen = set()
    per_start = []
    for start in starts:
        if (
            len(start["admissions"]) != len(plan["seeds"])
            or {a["seed"] for a in start["admissions"]} != set(plan["seeds"])
            or not all(a["passed"] for a in start["admissions"])
        ):
            raise ValueError("Numerical admission coverage mismatch")
        if plan.get("timer_boundary") == GRAPH_BOUNDARY and not all(
            a.get("replay_vs_eager", {}).get(arm, {}).get("passed") is True
            for a in start["admissions"]
            for arm in ("baseline", "candidate")
        ):
            raise ValueError("Missing or failed CUDA graph replay admission")
        for row in start["records"]:
            _record_timing(plan, start["start"], row, timer, seen, by_setting)
        local = []
        local_baseline, local_candidate = [], []
        for seed in plan["seeds"]:
            baseline = by_setting[(start["start"], seed, "baseline")]
            candidate = by_setting[(start["start"], seed, "candidate")]
            if len(baseline) != plan["rounds"] or len(candidate) != plan["rounds"]:
                raise ValueError("Incomplete paired schedule")
            values = {(r["round"], r["arm"]): r[timer] for r in start["records"] if r["seed"] == seed}
            paired = statistics.median(
                values[(r, "candidate")] / values[(r, "baseline")] for r in range(plan["rounds"])
            )
            ratios.append(paired)
            local.append(paired)
            local_baseline.append(statistics.median(baseline))
            local_candidate.append(statistics.median(candidate))
        per_start.append(
            statistics.median(local)
            if plan["estimator"] == "paired_ratio"
            else statistics.median(local_candidate) / statistics.median(local_baseline)
        )
    baseline_medians = [statistics.median(v) for (*_, arm), v in by_setting.items() if arm == "baseline"]
    candidate_medians = [statistics.median(v) for (*_, arm), v in by_setting.items() if arm == "candidate"]
    ratio = (
        statistics.median(ratios)
        if plan["estimator"] == "paired_ratio"
        else statistics.median(candidate_medians) / statistics.median(baseline_medians)
    )
    spread = 100 * (max(per_start) - min(per_start)) / statistics.median(per_start)
    arm_timings = {}
    for name in ("baseline", "candidate"):
        windows = [row for start in starts for row in start["records"] if row["arm"] == name]
        first = [
            row
            for start in starts
            for row in start.get("first_use", [])
            if row["arm"] == name and row["seed"] == plan["seeds"][0]
        ]
        arm_timings[name] = {
            "warm_median_host_ms": statistics.median(row["host_ms"] for row in windows),
            "warm_median_gpu_ms": statistics.median(row["gpu_ms"] for row in windows) if timer == "gpu_ms" else None,
        }
        if first:
            arm_timings[name].update(
                first_seed_prepare_median_host_ms=statistics.median(row["prepare_host_ms"] for row in first),
                first_seed_first_call_median_host_ms=statistics.median(row["first_call_host_ms"] for row in first),
            )
        if any("pytorch_transient_peak_bytes" in row for row in windows):
            arm_timings[name]["max_pytorch_transient_bytes"] = max(
                row["pytorch_transient_peak_bytes"] for row in windows
            )
    noisy = spread > plan["max_start_spread_pct"]
    regression = 100 * (ratio - 1) > plan["regression_budget_pct"]
    native = timer == "gpu_ms" and all(
        {receipt["seed"] for receipt in start.get("execution_receipts", [])} == set(plan["seeds"])
        and all(
            receipt[arm].get("native") is True
            for receipt in start.get("execution_receipts", [])
            for arm in ("baseline", "candidate")
        )
        for start in starts
    )
    return {
        "status": "invalid-noisy"
        if noisy
        else "release-decision-required"
        if regression
        else "within-predeclared-budget",
        "passed": native and not noisy and not regression,
        "native_performance_lane": native,
        "candidate_over_baseline": ratio,
        "saving_pct": 100 * (1 - ratio),
        "start_ratios": per_start,
        "start_spread_pct": spread,
        "timer": timer,
        "estimator": plan["estimator"],
        "arm_timings": arm_timings,
        "slower_than_baseline": ratio > 1.0,
        "regression_budget_exceeded": regression,
        "timer_boundary": plan.get("timer_boundary", LAYER_BOUNDARY),
        "starts": starts,
        "qualification_limit": "Declared timing boundary only; no full-runtime or overlap qualification is inferred",
    }
