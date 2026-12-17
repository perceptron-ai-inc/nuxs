"""Run diagonal DeepEP experts through the modular kernel or the upstream vLLM layer."""

from __future__ import annotations

import os
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from ...contract import ExecutionRoutes, LogicalRoutes
from ...reference import SharedExpert
from ...weights import FP8_BLOCK_SIZE, ExpertBankShape
from .._ep_bundle import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_EXPERTS, TOP_K
from . import require_native_dependencies, to_optimized_ep_routes
from ._layer import layer_profile, run_native_layer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

    from ...contract import GatedActivation, NullExpertConfig
    from ._layer import _ExpertWeights, _Forward
    from .shared import NativeEPAuxSharedExperts
    from .transport import NativeEPOptimizedPrepareAndFinalize

    type _Observe = Callable[
        [
            str,
            torch.Tensor,
            torch.Tensor,
            ExecutionRoutes | tuple[torch.Tensor, NullExpertConfig],
            torch.nn.Module | None,
            NativeEPOptimizedPrepareAndFinalize,
        ],
        None,
    ]

WARMUP_STEPS = 3
DEEPEP_TIMEOUT = timedelta(minutes=3)
DEEPEP_CAPACITY = 128
DEEPEP_TOKENS = 8

# Diagonal experts let us predict remote results without gathering any weight banks.
GATE_GAIN = 1 / 32
UP_GAIN = 2 * GATE_GAIN
EXPERTS_PER_GAIN = 32
DOWN_GAIN_STEP = 1 / 16
INACTIVE_LOGIT = -20


def _synthetic_shared(device: torch.device) -> SharedExpert:
    # The native runner schedules the whole gated shared branch as one module.
    up = torch.nn.Linear(HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE, bias=False, device=device, dtype=torch.bfloat16)
    down = torch.nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False, device=device, dtype=torch.bfloat16)
    gate = torch.nn.Linear(HIDDEN_SIZE, 1, bias=False, device=device, dtype=torch.bfloat16)
    return SharedExpert(up.weight, down.weight, gate=gate)


def _synthetic_gate_up(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    gate = torch.zeros((INTERMEDIATE_SIZE, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    up = torch.zeros_like(gate)
    gate.diagonal().fill_(GATE_GAIN)
    up.diagonal().fill_(UP_GAIN)
    return gate, up


def _synthetic_down_scale(expert: int) -> float:
    return (expert // EXPERTS_PER_GAIN + 1) * DOWN_GAIN_STEP


def _set_vllm_pattern(logits: torch.Tensor, pattern: str, rank: int, world: int) -> None:
    # Only the next rank's experts outrank the inactive slots. Raising the one physical
    # null logit displaces some or all of those experts without replacing the captured tensors.
    logits.fill_(INACTIVE_LOGIT)
    remote = ((rank + 1) % world) * (NUM_EXPERTS // world)
    logits[:, remote : remote + TOP_K] = torch.arange(TOP_K, 0, -1, dtype=torch.float32, device=logits.device)
    if pattern == "all-null" or (pattern == "empty-source" and rank == 0):
        logits[:, -1] = -INACTIVE_LOGIT
    elif pattern == "mixed":
        logits[:, -1] = TOP_K // 2 + 1


def _synthetic_weights(rank: int, world: int, *, fp8: bool) -> Iterator[_ExpertWeights]:
    # The loader consumes this iterator inside its CUDA device context, one local expert at a time.
    local_experts = NUM_EXPERTS // world
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    gate_up = torch.cat(_synthetic_gate_up("cuda")).to(dtype)
    up_shape, down_shape = ExpertBankShape(local_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE).block128_scale_shapes()
    up_scales = torch.ones(up_shape[1:]) if fp8 else None
    down_scale = torch.ones(down_shape[1:]) if fp8 else None
    for expert in range(rank * local_experts, (rank + 1) * local_experts):
        down = torch.zeros((HIDDEN_SIZE, INTERMEDIATE_SIZE), dtype=torch.bfloat16)
        down.diagonal().fill_(_synthetic_down_scale(expert))
        yield gate_up, down.to(dtype), up_scales, down_scale


def _require_finite(output: torch.Tensor) -> None:
    if not torch.isfinite(output).all():
        raise RuntimeError("Nonfinite DeepEP output")


def _execute_vllm(
    forward: _Forward,
    *,
    semantics: NullExpertConfig,
    shared_layer: torch.nn.Module | None,
    transport: NativeEPOptimizedPrepareAndFinalize,
    rank: int,
    world: int,
    graph: bool,
    observe: _Observe | None,
) -> None:
    # Import native APIs only inside the configured vLLM workspace.
    from vllm.distributed import graph_capture
    from vllm.v1.worker.workspace import lock_workspace

    from .transport import require_current_workspace_healthy

    x = torch.randn((DEEPEP_TOKENS, HIDDEN_SIZE), dtype=torch.bfloat16)
    logits = torch.empty((DEEPEP_TOKENS, NUM_EXPERTS + 1), dtype=torch.float32)
    _set_vllm_pattern(logits, "active", rank, world)
    for _ in range(WARMUP_STEPS):
        forward(x, logits)
    torch.cuda.synchronize()
    # A zero-row source must still receive work before fixed-shape capture.
    rows = 0 if rank == 0 else DEEPEP_TOKENS
    empty_across_dp = torch.full((world,), DEEPEP_TOKENS, dtype=torch.int32, device="cpu")
    empty_across_dp[0] = 0
    output = forward(x[:rows], logits[:rows], empty_across_dp)
    torch.cuda.synchronize()
    _require_finite(output)
    if observe is not None:
        observe("empty-source", output, x[:rows], (logits[:rows], semantics), shared_layer, transport)
    lock_workspace()
    if graph:
        captured = torch.cuda.CUDAGraph()
        dist.barrier()
        # Native collective graph lifecycle, including TP=1 group hooks.
        with graph_capture(x.device) as context, torch.cuda.graph(captured, stream=context.stream):
            graph_output = forward(x, logits)
    for pattern in ("active", "mixed", "empty-source", "all-null", "active"):
        _set_vllm_pattern(logits, pattern, rank, world)
        if graph:
            require_current_workspace_healthy()
            captured.replay()
            output = graph_output
        else:
            output = forward(x, logits)
        torch.cuda.synchronize()
        _require_finite(output)
        if observe is not None:
            observe(pattern, output, x, (logits, semantics), shared_layer, transport)


def _run_vllm_layer(
    *,
    fp8: bool,
    graph: bool,
    shared: bool,
    store: dist.Store | None,
    activation: GatedActivation,
    observe: _Observe | None,
) -> dict[str, str | int]:
    profile = layer_profile(fp8=fp8, graph=graph, activation=activation)
    world, rank = profile.ep_size, int(os.environ["RANK"])
    run_native_layer(
        profile=profile,
        tokens=DEEPEP_TOKENS,
        weights=_synthetic_weights(rank, world, fp8=fp8),
        execute=partial(_execute_vllm, rank=rank, world=world, graph=graph, observe=observe),
        store=store,
        shared_factory=_synthetic_shared if shared else None,
    )
    return {
        "backend": "deepep_v1_native_real_row",
        "activation": activation,
        "lifecycle": "upstream_vllm_layer",
        "ep_size": world,
        "fp8": fp8,
        "graph_replay": graph,
        "shared": shared,
        "rank": rank,
        "status": "passed",
    }


def _set_deepep_pattern(
    ids: torch.Tensor, weights: torch.Tensor, pattern: str, rank: int, world: int, local_experts: int
) -> None:
    remote = ((rank + 1) % world) * local_experts
    route_ids = torch.arange(TOP_K, device=ids.device).expand(ids.shape[0], -1) + remote
    if pattern == "duplicates":
        route_ids = route_ids.clone()
        route_ids[:, 1] = remote
        route_ids[:, 3:] = NUM_EXPERTS
    elif (pattern == "empty-source" and rank == 0) or pattern == "all-null":
        route_ids = torch.full_like(route_ids, NUM_EXPERTS)
    route_weights = torch.full_like(weights, 1 / TOP_K)
    route_weights[:, 2] = 0.0  # Zero-weight real IDs must still dispatch.
    lowered = to_optimized_ep_routes(LogicalRoutes(route_weights, route_ids), num_real_experts=NUM_EXPERTS)
    ids.copy_(lowered.expert_ids)
    weights.copy_(lowered.weights)


def _deepep_forward(
    kernel: FusedMoEKernel,
    w1: torch.Tensor,
    w2: torch.Tensor,
    shared_wrapper: NativeEPAuxSharedExperts | None,
    source: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder

    from .transport import require_current_workspace_healthy

    require_current_workspace_healthy()
    if shared_wrapper is not None:
        shared_wrapper.maybe_sync_shared_experts_stream(source)
        shared_wrapper(source, SharedExpertsOrder.MULTI_STREAM_OVERLAPPED)
    routed: torch.Tensor = kernel.apply(
        source,
        w1,
        w2,
        route_weights,
        route_ids,
        MoEActivation.SILU,
        NUM_EXPERTS,
        None,
        False,
        shared_experts=shared_wrapper,
        shared_experts_input=source,
    )
    output: torch.Tensor = routed if shared_wrapper is None else (routed + shared_wrapper.output).to(torch.bfloat16)
    return output


def _run_deepep_kernel(
    *,
    fp8: bool = False,
    activation: GatedActivation = "swiglu",
    graph: bool = False,
    shared: bool = False,
    rdma_only: bool = False,
    store: dist.Store | None,
    observe: _Observe | None,
    before_close: Callable[[], None] | None,
) -> dict[str, str | int]:
    rank = int(os.environ["RANK"])
    world = layer_profile(fp8=fp8, graph=graph, activation=activation).ep_size
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    require_native_dependencies()
    # vLLM and DeepEP initialize CUDA state, so bind the rank's device before importing either.
    from nuxs_kernels import deep_ep
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import BatchedTritonExperts
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
    from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import DeepEPLLPrepareAndFinalize
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
    from vllm.v1.worker.workspace import init_workspace_manager, lock_workspace, reset_workspace_manager

    from .shared import NativeEPAuxSharedExperts
    from .transport import (
        install_deepep,
        mark_current_workspace_unhealthy,
        require_current_workspace_healthy,
    )

    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, timeout=DEEPEP_TIMEOUT)
    device = torch.device("cuda", local_rank)
    local_experts = NUM_EXPERTS // world
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=world,
        ep_size=world,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=rank,
        ep_rank=rank,
        sp_size=1,
        use_ep=True,
        all2all_backend="deepep_low_latency",
        enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_local_experts=local_experts,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.Custom,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        moe_backend="triton",
        max_num_tokens=DEEPEP_CAPACITY,
    )
    weight_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    w1 = torch.cat(_synthetic_gate_up(device)).to(weight_dtype).expand(local_experts, -1, -1).contiguous()
    w2 = torch.zeros((local_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device)
    for expert, weight in enumerate(w2):
        weight.diagonal().fill_(_synthetic_down_scale(rank * local_experts + expert))
    w2 = w2.to(weight_dtype)
    up_shape, down_shape = ExpertBankShape(local_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE).block128_scale_shapes()
    quant = FusedMoEQuantConfig.make(
        quant_dtype=torch.float8_e4m3fn if fp8 else None,
        block_shape=[FP8_BLOCK_SIZE, FP8_BLOCK_SIZE] if fp8 else None,
        w1_scale=torch.ones(up_shape, device=device) if fp8 else None,
        w2_scale=torch.ones(down_shape, device=device) if fp8 else None,
    )
    rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(DEEPEP_CAPACITY, HIDDEN_SIZE, world, NUM_EXPERTS)
    buffer = deep_ep.Buffer(
        dist.group.WORLD,
        num_rdma_bytes=rdma_bytes,
        low_latency_mode=True,
        num_qps_per_rank=local_experts,
        # The SDK permits intranode NVLink; RDMA-only separately qualifies NVSHMEM IBGDA transport.
        allow_nvlink_for_low_latency_mode=not rdma_only,
        explicitly_destroy=True,
    )
    native = DeepEPLLPrepareAndFinalize(buffer, DEEPEP_CAPACITY, world, use_fp8_dispatch=fp8)
    kernel = FusedMoEKernel(native, BatchedTritonExperts(config, quant, DEEPEP_CAPACITY, world))
    adapter = install_deepep(kernel, activation=activation)
    init_workspace_manager(device)
    x = torch.randn((DEEPEP_TOKENS, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    ids = torch.empty((DEEPEP_TOKENS, TOP_K), dtype=torch.int64, device=device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    shared_wrapper = None
    shared_layer = None
    if shared:
        shared_layer = _synthetic_shared(device).eval()
        shared_wrapper = NativeEPAuxSharedExperts.from_native(SharedExperts(shared_layer, config, False, lambda: True))
    forward = partial(_deepep_forward, kernel, w1, w2, shared_wrapper)
    captured = None
    graph_output = None
    try:
        _set_deepep_pattern(ids, weights, "active", rank, world, local_experts)
        for _ in range(WARMUP_STEPS):
            forward(x, ids, weights)
        torch.cuda.synchronize()
        # A true empty source rank, unlike all-null rows, must still dispatch/combine the peer work routed to it.
        rows = 0 if rank == 0 else DEEPEP_TOKENS
        output = forward(x[:rows], ids[:rows], weights[:rows])
        torch.cuda.synchronize()
        _require_finite(output)
        if observe is not None:
            observe(
                "empty-source", output, x[:rows], ExecutionRoutes(weights[:rows], ids[:rows]), shared_layer, adapter
            )
        lock_workspace()
        if graph:
            captured = torch.cuda.CUDAGraph()
            dist.barrier()
            with torch.cuda.graph(captured):
                graph_output = forward(x, ids, weights)
        for pattern in ("active", "duplicates", "empty-source", "all-null", "active"):
            _set_deepep_pattern(ids, weights, pattern, rank, world, local_experts)
            if captured is not None:
                assert graph_output is not None
                require_current_workspace_healthy()
                captured.replay()
                output = graph_output
            else:
                output = forward(x, ids, weights)
            torch.cuda.synchronize()
            _require_finite(output)
            if observe is not None:
                observe(pattern, output, x, ExecutionRoutes(weights, ids), shared_layer, adapter)
        if before_close is not None:
            before_close()
    except BaseException as error:
        mark_current_workspace_unhealthy(f"synthetic execution failed: {type(error).__name__}")
        # Unknown partial native work is not safe to retry, drain, or destroy.
        raise
    else:
        captured = None
        del graph_output
        torch.cuda.synchronize()
        dist.barrier()
        del forward
        kernel = adapter = native = None
        buffer.destroy()
        reset_workspace_manager()
        dist.destroy_process_group()
    return {
        "backend": "deepep_v1_native_real_row",
        "activation": activation,
        "ep_size": world,
        "fp8": fp8,
        "graph_replay": graph,
        "shared": shared,
        "rdma_only": rdma_only,
        "status": "passed",
        "rank": rank,
    }


def run_synthetic(
    *,
    vllm_layer: bool = False,
    fp8: bool = False,
    activation: GatedActivation = "swiglu",
    graph: bool = False,
    shared: bool = False,
    rdma_only: bool = False,
    repeat: int = 1,
    observe: _Observe | None = None,
    before_close: Callable[[], None] | None = None,
) -> Iterator[dict[str, str | int]]:
    """Run each synthetic batch sequence in a fresh process group.

    Observers receive the modular kernel's execution routes or the vLLM layer's
    (logits, config) pair. Read the borrowed tensors before the next forward.
    """
    if vllm_layer and (rdma_only or before_close is not None):
        raise ValueError("Only the modular kernel owns the RDMA settings and buffer teardown")
    store = next(dist.rendezvous("env://", timeout=DEEPEP_TIMEOUT))[0] if repeat > 1 else None
    for generation in range(repeat):
        # Never reuse Gloo peer addresses from a previous process group.
        group_store = dist.PrefixStore(f"deepep-synthetic-{generation}", store) if store is not None else None
        if vllm_layer:
            yield _run_vllm_layer(
                fp8=fp8, activation=activation, graph=graph, shared=shared, store=group_store, observe=observe
            )
        else:
            yield _run_deepep_kernel(
                fp8=fp8,
                activation=activation,
                graph=graph,
                shared=shared,
                rdma_only=rdma_only,
                store=group_store,
                observe=observe,
                before_close=before_close,
            )
