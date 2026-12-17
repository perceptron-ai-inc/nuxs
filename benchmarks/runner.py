"""Check a synthetic layer, seal a native preset, or run a paired comparison."""

import argparse
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    # Use an installed package first, falling back to the checkout for direct runs.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from bench_gates import Gate, compare_observations, execution_observations
from bench_layer import ExpertPlacement, LayerArm, LayerProfile, RoutePattern, torch_reference
from bench_paired import (
    EXECUTION_BOUNDARY,
    FRESH_JIT,
    GRAPH_BOUNDARY,
    TRAINING_FACTORIES,
    factory,
    runtime_receipt,
    summarize,
    validate_plan,
    validate_source_pins,
)
from bench_presets import PRESETS, make_plan

from nuxs import BackendUnavailableError, UnsupportedProfileError

RUNNER = Path(__file__).resolve()
ROOT = RUNNER.parents[1]
ARMS = ("baseline", "candidate")
GEOMETRY = ("D", "F", "E", "M", "K", "T")


def _launch_start(plan_bytes, start, *, timeout, env):
    """Start this same runner with fresh CUDA state and an immutable copy of the plan."""
    command = [sys.executable, str(RUNNER), "--worker", str(start)]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        cwd=ROOT,
        env=env,
    ) as process:
        try:
            stdout, stderr = process.communicate(plan_bytes, timeout=timeout)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _timed(call, device, replays):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated = torch.cuda.memory_allocated(device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.perf_counter_ns()
        begin.record(torch.cuda.current_stream(device))
        for _ in range(replays):
            call()
        end.record(torch.cuda.current_stream(device))
        end.synchronize()
        host_ms = (time.perf_counter_ns() - start) / 1e6 / replays
        gpu_ms = begin.elapsed_time(end) / replays
        return {
            "gpu_ms": gpu_ms,
            "host_ms": host_ms,
            "pytorch_transient_peak_bytes": torch.cuda.max_memory_allocated(device) - allocated,
        }
    start = time.perf_counter_ns()
    for _ in range(replays):
        call()
    return {"gpu_ms": None, "host_ms": (time.perf_counter_ns() - start) / 1e6 / replays}


def _memory(device):
    if device.type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    return {
        "pytorch_allocated_bytes": torch.cuda.memory_allocated(device),
        "pytorch_reserved_bytes": reserved,
        "device_used_bytes": total - free,
        "device_used_minus_pytorch_reserved_bytes": total - free - reserved,
    }


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _CapturedLayer:
    """Keep each graph, its private output storage and static input owners alive together."""

    def __init__(self, arm, device):
        self.arm = arm
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                arm.execute()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = arm.execute()

    def replay_snapshot(self):
        # Two consecutive replays catch gradients that accumulate instead of overwriting.
        self.graph.replay()
        self.graph.replay()
        return self.arm.snapshot(*self.result)


def _admit_training(arms, eager, gate, captures):
    """Check each routing workload against its own PyTorch reference."""
    references, replays = {}, {}
    for name, arm in arms.items():
        observed = eager[name]
        if captures:
            observed = captures[name].replay_snapshot()
            replays[name] = compare_observations(observed, eager[name], gate=gate)
        reference = torch_reference(arm.profile, arm.device).run()
        references[name] = compare_observations(observed, reference, gate=gate)
        del reference
    passed = all(check["passed"] for check in (*references.values(), *replays.values()))
    return {"passed": passed, "vs_reference": references, "replay_vs_eager": replays}


def _timing_calls(arms, device, boundary):
    if boundary == GRAPH_BOUNDARY:
        captures = {name: _CapturedLayer(arm, device) for name, arm in arms.items()}
        return {name: capture.graph.replay for name, capture in captures.items()}, captures
    execute_only = boundary == EXECUTION_BOUNDARY
    return {name: arm.execute if execute_only else arm.run for name, arm in arms.items()}, {}


def _pair_worker(plan, start_index):
    # The parent validates the plan once. Runtime and loaded sources are process-specific.
    runtime = runtime_receipt(plan["device"])
    if runtime != plan["runtime"]:
        raise ValueError("Runtime differs from predeclared comparison policy")
    pins = plan["source_pins"]
    package_root = validate_source_pins(pins, ROOT)
    make = {arm: factory(plan[arm], pins, package_root, ROOT) for arm in ARMS}
    device = torch.device(plan["device"])
    gate = Gate(plan["gate"])
    records, admissions, execution_receipts, first_use = [], [], [], []
    for seed in plan["seeds"]:
        profile = plan["profile"] | {"seed": seed}
        arms, observations = {}, {}
        for name in ARMS if start_index % 2 == 0 else reversed(ARMS):
            _sync(device)
            before = _memory(device)
            started = time.perf_counter_ns()
            arm = arms[name] = make[name](profile, plan["device"])
            _sync(device)
            prepared_ms = (time.perf_counter_ns() - started) / 1e6
            prepared = _memory(device)
            started = time.perf_counter_ns()
            output = arm.run()
            _sync(device)
            first_call_ms = (time.perf_counter_ns() - started) / 1e6
            first_use.append(
                {
                    "seed": seed,
                    "arm": name,
                    "prepare_host_ms": prepared_ms,
                    "first_call_host_ms": first_call_ms,
                    "memory_before": before,
                    "memory_prepared": prepared,
                    "memory_after_first_call": _memory(device),
                }
            )
            # An arm may return borrowed storage that the other arm can overwrite.
            observations[name] = {key: value.detach().clone() for key, value in output.items()}
            del output
        execution_receipts.append({"seed": seed, **{name: arm.execution_receipt() for name, arm in arms.items()}})
        calls, captures = _timing_calls(arms, device, plan["timer_boundary"])
        if (plan["baseline"], plan["candidate"]) == TRAINING_FACTORIES:
            admission = _admit_training(arms, observations, gate, captures)
        else:
            admission = compare_observations(observations["candidate"], observations["baseline"], gate=gate)
        admissions.append({"seed": seed, **admission})
        if not admission["passed"]:
            return {
                "status": "numerical-rejection",
                "start": start_index,
                "admissions": admissions,
                "records": [],
                "runtime": runtime,
                "first_use": first_use,
            }
        del observations
        for _ in range(plan["warmup"]):
            for call in calls.values():
                call()
        for round_index in range(plan["rounds"]):
            order = ARMS if (round_index + start_index) % 2 == 0 else reversed(ARMS)
            for order_index, name in enumerate(order):
                records.append(
                    {
                        "start": start_index,
                        "seed": seed,
                        "round": round_index,
                        "order_index": order_index,
                        "arm": name,
                        **_timed(calls[name], device, plan["replays"]),
                    }
                )
        del call, calls, captures, arms, arm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "status": "measured",
        "start": start_index,
        "records": records,
        "admissions": admissions,
        "runtime": runtime,
        "execution_receipts": execution_receipts,
        "first_use": first_use,
    }


def _run_pair(plan_path, output, *, timeout):
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    validate_plan(plan)
    if output.exists():
        raise FileExistsError(output)
    results = []
    for start in range(plan["starts"]):
        try:
            cache = TemporaryDirectory(prefix="nes-bench-") if plan["jit_policy"] == FRESH_JIT else nullcontext()
            with cache as directory:
                env = os.environ.copy()
                if directory is not None:
                    for key in (
                        "TRITON_CACHE_DIR",
                        "DG_JIT_CACHE_DIR",
                        "QUACK_CACHE_DIR",
                        "CUDA_CACHE_PATH",
                        "TORCHINDUCTOR_CACHE_DIR",
                        "TORCH_EXTENSIONS_DIR",
                    ):
                        env[key] = str(Path(directory) / key)
                process = _launch_start(plan_bytes, start, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            results.append({"start": start, "status": "blocked-timeout"})
            continue
        try:
            result = json.loads(process.stdout.splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            result = {
                "start": start,
                "status": "failed-worker",
                "returncode": process.returncode,
                "stderr": process.stderr.decode(errors="replace")[-4000:],
            }
        if process.returncode and result.get("status") == "measured":
            result["status"] = "failed-worker"
        results.append(result)
    report = {
        "schema_version": 2,
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "plan": plan,
        "comparison": {"check": "performance", **summarize(plan, results)},
    }
    with output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report["comparison"]


def _check_layer(args):
    options = vars(args)
    settings = {key: options[key] for key in (*GEOMETRY, "max_resident_bytes") if options[key] is not None}
    profile = LayerProfile(
        **settings,
        training=args.training,
        route=args.route,
        fp8=args.backend == "local-fp8",
    )
    candidate = LayerArm(profile, args.backend, args.device)
    actual = candidate.run()
    if profile.fp8:
        decision = execution_observations(
            actual,
            output_shape=(profile.T, profile.D),
            device=args.device,
            expect_zero=profile.route == RoutePattern.ALL_NULL and not profile.shared,
        )
    else:
        expected = torch_reference(profile, args.device).run()
        decision = compare_observations(actual, expected)
    return {
        "status": "passed" if decision["passed"] else "failed",
        "backend": args.backend,
        "reference_only": args.backend == "torch-reference",
        "decision": decision,
        "executed_backend": candidate.execution_receipt(),
        "scope": "One synthetic layer, without timing",
    }


def _failure(error):
    blocked = isinstance(error, (ImportError, BackendUnavailableError, UnsupportedProfileError))
    return {
        "status": "blocked" if blocked else "failed",
        "error_type": type(error).__name__,
        "error": str(error),
    }


def _preset(args, parser):
    if args.device != "cuda":
        parser.error("Presets use cuda; select the GPU with CUDA_VISIBLE_DEVICES in the existing step")
    try:
        plan = make_plan(
            args.name,
            runtime=runtime_receipt(args.device),
            device=args.device,
            root=ROOT,
            route=args.route,
            placement=args.placement,
            fresh_jit=args.fresh_jit,
            timing=args.timing,
            tokens=args.tokens,
            forward_only=args.forward_only,
        )
        with args.output.open("x") as stream:
            stream.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, BackendUnavailableError) as error:
        parser.exit(2, f"BLOCKED: {error}\n")
    print(f"Sealed {args.name}: {args.output}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        start = int(sys.argv[2])
        try:
            result = _pair_worker(json.load(sys.stdin.buffer), start)
        except Exception as error:  # noqa: BLE001 - Return a machine-readable isolated-worker failure.
            result = {"start": start, **_failure(error)}
        print(json.dumps(result, allow_nan=False))
        return 0 if result["status"] == "measured" else 2

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    layer = sub.add_parser("layer", help="check execution for local FP8 or compare other layers with PyTorch")
    layer.add_argument("--backend", choices=("torch-reference", "fused", "local-bf16", "local-fp8"), required=True)
    layer.add_argument("--device", default="cpu")
    for name in GEOMETRY:
        layer.add_argument(f"--{name}", type=int)
    layer.add_argument("--training", action="store_true")
    layer.add_argument("--route", type=RoutePattern, choices=RoutePattern, default=RoutePattern.MIXED)
    layer.add_argument("--max-bytes", dest="max_resident_bytes", type=int)
    sub.add_parser("presets", help="list native benchmark presets")
    preset = sub.add_parser("preset", help="write a named native comparison plan")
    preset.add_argument("name", choices=PRESETS)
    preset.add_argument("--output", type=Path, required=True)
    preset.add_argument("--device", default="cuda")
    preset.add_argument("--route", type=RoutePattern, choices=RoutePattern)
    preset.add_argument("--timing", choices=("execution-only", "end-to-end", "cuda-graph"))
    preset.add_argument("--tokens", type=int, help="tokens per training step")
    preset.add_argument("--forward-only", action="store_true", help="time the forward pass without loss or backward")
    preset.add_argument("--placement", type=ExpertPlacement, choices=ExpertPlacement, default=ExpertPlacement.HOT)
    preset.add_argument("--fresh-jit", action="store_true", help="use fresh JIT cache directories for each start")
    pair = sub.add_parser("paired", help="run a plan in independent processes and write the comparison report")
    pair.add_argument("--plan", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    pair.add_argument("--timeout", type=int, default=1800, help="seconds allowed for each worker start")
    args = parser.parse_args()
    match args.command:
        case "layer":
            try:
                result = _check_layer(args)
            except Exception as error:  # noqa: BLE001 - Return a machine-readable layer failure.
                result = _failure(error)
            result["check"] = "execution" if args.backend == "local-fp8" else "numerical"
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["status"] == "passed" else 2
        case "presets":
            for name, settings in PRESETS.items():
                print(f"{name:20} T={settings.tokens}")
            return 0
        case "preset":
            _preset(args, preset)
            return 0
        case "paired":
            if args.timeout <= 0:
                pair.error("--timeout must be positive")
            comparison = _run_pair(args.plan, args.output, timeout=args.timeout)
            print(json.dumps({key: value for key, value in comparison.items() if key != "starts"}, indent=2))
            return 0 if comparison["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
