"""Run a local layer, a distributed layer under torchrun, or supplied FP8 requests."""

from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from nuxs import SharedExpert
from nuxs.contract import (
    GATED_ACTIVATIONS,
    BackendUnavailableError,
    LogicalRoutes,
    NullExpertConfig,
    UnsupportedProfileError,
)
from nuxs.inference._ep_bundle import MANAGED_RANKS
from nuxs.inference.deepep._layer import run_vllm_layer
from nuxs.inference.deepep.fixtures import run_synthetic
from nuxs.inference.local import RouterProjection, prepare_local
from nuxs.inference.megamoe import (
    DEEPGEMM_COMMIT,
    TP8_35B,
    TP8_397B,
    MegaMoESpec,
    MegaMoETopology,
    RowLimit,
    SharedLayout,
    TPRowPlan,
)
from nuxs.inference.megamoe._layer import run_megamoe_bundle
from nuxs.inference.megamoe.fixtures import natural_weights, shared_weights
from nuxs.inference.megamoe.runtime import (
    MegaMoEExecutor,
    MegaMoEGraph,
    MegaMoELayer,
    MegaMoEWorkspace,
)
from nuxs.reference import gated_experts, route_reference
from nuxs.tolerance import compare_bf16
from nuxs.weights import ExpertBankShape

SEED = 42
WARMUP_STEPS = 3

# Small, block-aligned banks for local and generic MegaMoE runs.
SMALL_BANK = ExpertBankShape(8, 256, 128)
LOCAL_INPUT_STD = 1 / 8
LOCAL_WEIGHT_STD = 1 / 32
LOCAL_FP8_SCALE = 1 / 128
MEGAMOE_INPUT_STD = 0.2
MEGAMOE_TOP_K = 4
INACTIVE_LOGIT = -20
LOCAL_BF16_RTOL, LOCAL_BF16_ATOL = 0.03, 2e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    examples = parser.add_subparsers(dest="example", required=True)

    local = examples.add_parser("local", help="run a single GPU with synthetic BF16 or FP8 weights")
    local.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
    local.add_argument("--tokens", type=int, default=129, help="default exercises router row padding")

    deepep = examples.add_parser("deepep", help="run DeepEP with torchrun on 2 or 8 GPUs")
    deepep.add_argument("--fp8", action="store_true")
    deepep.add_argument("--graph", action="store_true")
    deepep.add_argument("--shared", action="store_true")
    deepep.add_argument("--vllm-layer", action="store_true", help="load and run a complete vLLM layer")
    deepep.add_argument("--input-dir", help="with --vllm-layer, read one BF16 tensor bundle per rank")
    deepep.add_argument("--output-dir", help="write one response file per rank without overwriting")
    deepep.add_argument("--repeat", type=int, default=1)
    deepep.add_argument("--rdma-only", action="store_true", help="disable NVLink for low-level transport")

    megamoe = examples.add_parser("megamoe", help="run synthetic MegaMoE layers with torchrun on 1, 2 or 8 GPUs")
    megamoe.add_argument("--profile", choices=("generic", "tp2", "tp8-35b", "tp8-397b"), default="generic")
    megamoe.add_argument("--rows", type=int, default=17)
    megamoe.add_argument("--layers", type=int, default=2)
    megamoe.add_argument("--graph", action="store_true")
    megamoe.add_argument("--shared-layout", choices=("replicated", "tp_sharded"), default="replicated")
    megamoe.add_argument("--row-policy", choices=("16k", "benchmark32k"), default="16k")

    managed = examples.add_parser("managed", help="run supplied FP8 bundles under torchrun on two local GPUs")
    managed.add_argument("--backend", required=True, choices=("deepep", "megamoe"))
    managed.add_argument("--input-dir", required=True, type=Path, help="directory containing rank-0.pt and rank-1.pt")
    managed.add_argument("--output-dir", required=True, type=Path, help="root for a new backend-named result directory")

    for command in (local, deepep, megamoe, managed):
        command.add_argument(
            "--activation", choices=GATED_ACTIVATIONS, default="swiglu", help="routed expert activation"
        )

    args = parser.parse_args()
    torch.manual_seed(SEED + int(os.environ.get("RANK", "0")))
    match args.example:
        case "local":
            try:
                with torch.inference_mode():
                    run_local(args)
            except (BackendUnavailableError, UnsupportedProfileError) as exc:
                raise SystemExit(f"BLOCKED: {exc}") from exc
        case "deepep":
            run_deepep(args, deepep)
        case "megamoe":
            run_megamoe(args, megamoe)
        case "managed":
            run_managed(args, managed)


def run_local(args):
    if not torch.cuda.is_available():
        raise BackendUnavailableError("this example needs an existing CUDA SM90 allocation; no allocation is created")
    t = args.tokens
    e, d, f = SMALL_BANK
    config = NullExpertConfig(
        e, num_null_slots=e, top_k=e, shared_expert_mode="sigmoid_gated_additive", activation=args.activation
    )
    x = torch.randn(t, d, device="cuda", dtype=torch.bfloat16) * LOCAL_INPUT_STD
    router_weight = torch.randn(e + 1, d, device="cuda", dtype=torch.bfloat16) * LOCAL_WEIGHT_STD
    up = torch.randn(e, 2 * f, d, device="cuda", dtype=torch.bfloat16) * LOCAL_WEIGHT_STD
    down = torch.randn(e, d, f, device="cuda", dtype=torch.bfloat16) * LOCAL_WEIGHT_STD
    scales = {}
    if args.precision == "fp8":
        # The same scale in every block is enough to demonstrate the FP8 bank format.
        up = (up.float() / LOCAL_FP8_SCALE).to(torch.float8_e4m3fn)
        down = (down.float() / LOCAL_FP8_SCALE).to(torch.float8_e4m3fn)
        up_shape, down_shape = SMALL_BANK.block128_scale_shapes()
        scales = {
            "up_scales": torch.full(up_shape, LOCAL_FP8_SCALE, device="cuda"),
            "down_scales": torch.full(down_shape, LOCAL_FP8_SCALE, device="cuda"),
        }
    executor = prepare_local(config, up, down, num_tokens=t, **scales)
    router = RouterProjection(router_weight, num_tokens=t)
    logits = router(x)
    # The local executor takes the sigmoid gate separately so it can round before adding.
    shared_layer = SharedExpert(
        torch.randn(2 * f, d, device="cuda", dtype=torch.bfloat16) * LOCAL_WEIGHT_STD,
        torch.randn(d, f, device="cuda", dtype=torch.bfloat16) * LOCAL_WEIGHT_STD,
    )
    shared = shared_layer(x)
    shared_gate_weight = torch.randn(1, d, device="cuda", dtype=torch.bfloat16) * LOCAL_WEIGHT_STD
    shared_gate = torch.sigmoid(torch.nn.functional.linear(x, shared_gate_weight))
    output = executor(x, logits, shared_output=shared, shared_gate=shared_gate)
    routes = route_reference(logits, config)
    report = {
        **executor.receipt,
        **router.receipt,
        "output_shape": list(output.shape),
        "finite": bool(output.isfinite().all().item()),
        "selected_real_routes": int((routes.expert_ids < e).sum().item()),
        "capacity_routes": t * config.top_k,
    }
    if args.precision == "bf16":
        expected = gated_experts(x, up, down, routes, e, activation=config.activation)
        expected = shared_gate * shared + expected
        report["reference_max_abs_error"] = (output.float() - expected.float()).abs().max().item()
        torch.testing.assert_close(output.float(), expected.float(), rtol=LOCAL_BF16_RTOL, atol=LOCAL_BF16_ATOL)
        result = compare_bf16(output, expected)
        if not result.passed:
            raise AssertionError(f"Invalid local output: error={result.error_norm}, tolerance={result.bound}")
        report["reference_error_norm"] = result.error_norm
        report["reference_norm"] = result.reference_norm
    else:
        report["native_fp8_snapshot"] = "run tests/inference/local/test_cuda.py in native E8M0 mode"
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["finite"]:
        raise RuntimeError("optimized backend produced nonfinite output")


def run_deepep(args, parser):
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.rdma_only and args.vllm_layer:
        parser.error("--rdma-only is not an SDK layer configuration")
    if args.input_dir or args.output_dir:
        if not (args.vllm_layer and args.input_dir and args.output_dir):
            parser.error("supplied requests need --vllm-layer, --input-dir and --output-dir")
        if args.fp8 or args.graph or args.shared or args.repeat != 1:
            parser.error("supplied requests are BF16, eager, routed-only, with --repeat=1")
    with torch.inference_mode():
        if args.input_dir:
            record = run_vllm_layer(input_dir=args.input_dir, output_dir=args.output_dir, activation=args.activation)
            print(json.dumps(record))
            return
        for record in run_synthetic(
            fp8=args.fp8,
            activation=args.activation,
            graph=args.graph,
            shared=args.shared,
            vllm_layer=args.vllm_layer,
            rdma_only=args.rdma_only,
            repeat=args.repeat,
        ):
            print(json.dumps(record))


def _init_megamoe_groups(args, parser):
    if args.rows < 0 or args.layers < 1:
        parser.error("rows must be nonnegative and layers positive")
    if not torch.cuda.is_available():
        raise RuntimeError("BLOCKED: actual SM90 CUDA hardware and pinned native packages are required")
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world not in (1, 2, 8):
        raise UnsupportedProfileError("launch under torchrun with 1, 2 or 8 ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=device)
    group = dist.group.WORLD
    control = dist.new_group(ranks=list(range(world)), backend="gloo", timeout=timedelta(minutes=10))
    return world, device, group, control


def _megamoe_profile(args, world, max_rows):
    profile = {"tp8-35b": TP8_35B, "tp8-397b": TP8_397B}.get(args.profile)
    if profile is not None:
        if world != 8 or args.layers > profile.num_layers:
            raise UnsupportedProfileError("dedicated TP8 requires eight ranks and at most the profile's layer count")
        row_policy = RowLimit.BENCHMARK_32K if args.row_policy == "benchmark32k" else RowLimit.DEFAULT_16K
        spec = profile.spec(max_rows, row_policy)
        topology = MegaMoETopology(world, 1, world, profile)
        shared_width = profile.shared_intermediate_size
    else:
        if args.profile == "tp2" and world != 2:
            raise UnsupportedProfileError("hybrid TP2 requires two ranks")
        topology = MegaMoETopology(world, 1, world) if args.profile == "tp2" else MegaMoETopology(1, world, world)
        native_rows = max_rows if topology.tp_size == 1 else TPRowPlan(max_rows, 0, topology.tp_size).rows_per_rank
        local_experts, hidden_size, shared_width = SMALL_BANK
        spec = MegaMoESpec(local_experts * world, MEGAMOE_TOP_K, hidden_size, shared_width, native_rows, world)
        row_policy = RowLimit.DEFAULT_16K
    return spec, topology, shared_width, row_policy


def _set_megamoe_routes(routes, active, mode, *, rows, num_experts, tp_size, group):
    routes.expert_ids.copy_(active.expert_ids)
    routes.weights.copy_(active.weights)
    if mode == "all_null":
        routes.expert_ids.fill_(num_experts)
        routes.weights.zero_()
    elif mode == "source_all_null":
        count = rows if tp_size == 1 and group.rank() == 0 else 0
        if tp_size > 1:
            count = TPRowPlan(rows, 0, tp_size).valid_rows
        routes.expert_ids[:count].fill_(num_experts)
        routes.weights[:count].zero_()


def _run_layers(layers, value, selected):
    for layer in layers:
        result = layer.forward(value, selected)
        value = result.output
    return result


def run_megamoe(args, parser):
    world, device, group, control = _init_megamoe_groups(args, parser)
    max_rows = max(1, args.rows)
    spec, topology, shared_width, row_policy = _megamoe_profile(args, world, max_rows)
    config = NullExpertConfig(
        spec.num_experts,
        spec.num_experts,
        spec.top_k,
        shared_expert_mode="sigmoid_gated_additive",
        activation=args.activation,
    )
    layout = SharedLayout(args.shared_layout)
    stream = torch.cuda.Stream(device=device)
    graph = None
    with torch.cuda.stream(stream), torch.no_grad():
        workspace = MegaMoEWorkspace(
            spec,
            group,
            control_group=control,
            topology=topology,
            tp_group=group if topology.tp_size > 1 else None,
            max_model_rows=max_rows,
            row_limit=row_policy,
        )
        layers = []
        for index in range(args.layers):
            # Each layer needs one shared seed across TP peers and one distinct seed per expert shard.
            shared_seed = SEED + world + index * (world + 1)
            source = natural_weights(spec, seed=shared_seed + 1 + group.rank(), device=device)
            executor = MegaMoEExecutor(workspace, source, config)
            executor.require_source_retired()
            shared = shared_weights(
                spec.hidden_size,
                shared_width,
                tp_size=topology.tp_size,
                rank=group.rank() if topology.tp_size > 1 else 0,
                layout=layout,
                gated=True,
                seed=shared_seed,
                device=device,
            )
            layers.append(
                MegaMoELayer(executor, shared=shared, shared_intermediate_size=shared_width, shared_layout=layout)
            )
        hidden = torch.randn((args.rows, spec.hidden_size), device=device, dtype=torch.bfloat16) * MEGAMOE_INPUT_STD
        if topology.tp_size > 1:
            dist.broadcast(hidden, 0, group=group)
        logits = torch.randn((args.rows, spec.num_experts + 1), device=device, dtype=torch.float32)
        logits[:, -1] = INACTIVE_LOGIT
        if topology.tp_size > 1:
            dist.broadcast(logits, 0, group=group)
        active = route_reference(logits, config)
        # Selection is explicit reference math; expert execution is always native.
        routes = LogicalRoutes(active.weights.clone(), active.expert_ids.clone())
        run = partial(_run_layers, layers)
        for _ in range(WARMUP_STEPS):
            run(hidden, routes)
        stream.synchronize()
        if args.graph:
            graph = MegaMoEGraph(workspace, run, hidden, routes)
        for mode in ("source_all_null", "all_null", "active"):
            _set_megamoe_routes(
                routes,
                active,
                mode,
                rows=args.rows,
                num_experts=spec.num_experts,
                tp_size=topology.tp_size,
                group=group,
            )
            output = graph.replay().output if graph is not None else run(hidden, routes).output
            stream.synchronize()
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError("native output is nonfinite")
            print(
                json.dumps(
                    {
                        "backend": "deepgemm_sm90_megamoe",
                        "activation": args.activation,
                        "source": DEEPGEMM_COMMIT,
                        "profile": args.profile,
                        "rank": group.rank(),
                        "rows": args.rows,
                        "synthetic_layers": args.layers,
                        "mode": mode,
                        "graph": graph is not None,
                        "output_norm": float(output.float().norm()),
                        "status": "executed_not_numerically_qualified",
                    }
                ),
                flush=True,
            )
        if graph is not None:
            graph.close()
        for layer in reversed(layers):
            layer.close()
        workspace.close()
    dist.destroy_process_group(control)
    dist.destroy_process_group(group)


def run_managed(args, parser):
    if "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    rank, local_rank, world, local_world = (
        int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
    )
    if world != MANAGED_RANKS or local_world != MANAGED_RANKS or rank != local_rank:
        parser.error("managed inference requires two ranks on one host")
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("managed native inference requires Linux x86-64 and two visible Hopper GPUs")
    if args.backend == "deepep" and (
        os.environ.get("VLLM_USE_DEEP_GEMM") != "1" or os.environ.get("VLLM_USE_DEEP_GEMM_E8M0") != "0"
    ):
        parser.error("set VLLM_USE_DEEP_GEMM=1 VLLM_USE_DEEP_GEMM_E8M0=0 before launching torchrun")
    for peer in range(MANAGED_RANKS):
        shard = args.input_dir / f"rank-{peer}.pt"
        if not shard.is_file():
            parser.error(f"missing input shard: {shard}")
    if torch.cuda.device_count() < MANAGED_RANKS or torch.cuda.get_device_capability(local_rank) != (9, 0):
        parser.error("managed inference requires two visible Hopper (SM90) GPUs")
    destination = args.output_dir / args.backend
    # Reserve the directory once. Both backends enter collectives before either rank can write.
    if rank == 0:
        try:
            destination.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"output directory already exists: {destination}")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if args.backend == "deepep":
        with torch.inference_mode():
            record = run_vllm_layer(
                fp8=True, input_dir=args.input_dir, output_dir=destination, activation=args.activation
            )
    else:
        with torch.no_grad():
            record = run_megamoe_bundle(
                args.input_dir, destination, rank=rank, device=device, activation=args.activation
            )
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
