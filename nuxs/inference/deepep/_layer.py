"""Standalone vLLM MoE layer execution with the native DeepEP loader and runner."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from nuxs.contract import GATED_ACTIVATIONS, GatedActivation, NullExpertConfig
from nuxs.weights import FP8_BLOCK_SIZE

from .._ep_bundle import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MAX_REQUESTS,
    MAX_ROWS_PER_REQUEST,
    NULL_SLOTS,
    NUM_EXPERTS,
    TOP_K,
    load_rank_bundle,
)
from . import (
    DeepEPProfile,
    install_before_load,
    make_deepep_routing_function,
    require_native_dependencies,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import Protocol

    from vllm.model_executor.layers.fused_moe import MoERunner

    from .transport import NativeEPOptimizedPrepareAndFinalize

    type _ExpertWeights = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]

    class _Forward(Protocol):
        def __call__(
            self, x: torch.Tensor, logits: torch.Tensor, num_tokens_across_dp: torch.Tensor = ...
        ) -> torch.Tensor: ...

    class _Execute[Result](Protocol):
        def __call__(
            self,
            forward: _Forward,
            *,
            semantics: NullExpertConfig,
            shared_layer: torch.nn.Module | None,
            transport: NativeEPOptimizedPrepareAndFinalize,
        ) -> Result: ...


def layer_profile(*, fp8: bool, graph: bool, activation: GatedActivation = "swiglu") -> DeepEPProfile:
    world = int(os.environ["WORLD_SIZE"])
    profile = DeepEPProfile(
        world,
        quantization="e4m3_block128" if fp8 else "bf16",
        graph_mode="FULL_DECODE_ONLY" if graph else "NONE",
        activation=activation,
    )
    profile.validate()
    if int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world:
        raise ValueError("one-node native profile required")
    return profile


def run_vllm_layer(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    fp8: bool = False,
    activation: GatedActivation = "swiglu",
    store: dist.Store | None = None,
) -> dict[str, str | int]:
    """Run supplied per-rank requests in eager routed-only mode."""
    profile = layer_profile(fp8=fp8, graph=False, activation=activation)
    rank = int(os.environ["RANK"])
    bundle = load_rank_bundle(Path(input_dir) / f"rank-{rank}.pt", profile.ep_size, fp8=fp8)
    destination = Path(output_dir) / f"rank-{rank}.pt"
    if destination.exists():
        raise FileExistsError(destination)

    def weights() -> Iterator[_ExpertWeights]:
        for local, (up, down) in enumerate(zip(bundle.up, bundle.down, strict=True)):
            yield (
                up,
                down,
                bundle.up_scales[local] if bundle.up_scales is not None else None,
                bundle.down_scales[local] if bundle.down_scales is not None else None,
            )

    def execute(forward: _Forward, **_: object) -> list[torch.Tensor]:
        x = torch.empty(bundle.x.shape[1:], dtype=torch.bfloat16)
        logits = torch.empty(bundle.logits.shape[1:], dtype=torch.float32)
        outputs = []
        for hidden, physical_logits in zip(bundle.x, bundle.logits, strict=True):
            x.copy_(hidden)
            logits.copy_(physical_logits)
            actual = forward(x, logits).cpu()
            if not torch.isfinite(actual).all():
                raise RuntimeError("Nonfinite routed output")
            outputs.append(actual)
        return outputs

    outputs = run_native_layer(
        profile=profile,
        tokens=bundle.x.shape[1],
        requests=bundle.x.shape[0],
        weights=weights(),
        execute=execute,
        store=store,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        torch.save({"output": torch.stack(outputs)}, stream)
    return {
        "backend": "deepep_v1_native_real_row",
        "activation": profile.activation,
        "lifecycle": "upstream_vllm_layer",
        "ep_size": profile.ep_size,
        "requests": len(outputs),
        "rank": rank,
        "status": "execution-complete",
    }


def _load_weights(layer: MoERunner, weights: Iterable[_ExpertWeights], *, rank: int, world: int, fp8: bool) -> None:
    local_experts = NUM_EXPERTS // world
    experts = range(rank * local_experts, (rank + 1) * local_experts)
    for expert, (gate_up, down, up_scales, down_scale) in zip(experts, weights, strict=True):
        gate, up = gate_up.chunk(2)
        loaded = set(
            layer.load_weights(
                (
                    (f"{expert}.gate_proj.weight", gate),
                    (f"{expert}.up_proj.weight", up),
                    (f"{expert}.down_proj.weight", down),
                )
            )
        )
        if loaded != {"w13_weight", "w2_weight"}:
            raise RuntimeError(f"Native loader returned unexpected weights for expert {expert}: {loaded}")
        if fp8:
            if up_scales is None or down_scale is None:
                raise ValueError(f"Missing FP8 block scales for expert {expert}")
            gate_scale, up_scale = up_scales.chunk(2)
            for prefix, shard, scale in (
                ("w13", "w1", gate_scale),
                ("w13", "w3", up_scale),
                ("w2", "w2", down_scale),
            ):
                name = f"{prefix}_{layer.routed_experts.quant_method.weight_scale_name}"
                param = getattr(layer.routed_experts, name)
                if not param.weight_loader(param, scale, name, shard, expert, return_success=True):
                    raise RuntimeError(f"Native FP8 loader rejected expert {expert} {shard} scales")


def run_native_layer[Result](
    *,
    profile: DeepEPProfile,
    tokens: int,
    weights: Iterable[_ExpertWeights],
    execute: _Execute[Result],
    store: dist.Store | None,
    requests: int | None = None,
    shared_factory: Callable[[torch.device], torch.nn.Module] | None = None,
) -> Result:
    """Load local experts in placement order, then run requests within the native workspace lifetime."""
    world = profile.ep_size
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    graph = profile.graph_mode == "FULL_DECODE_ONLY"
    fp8 = profile.quantization == "e4m3_block128"
    torch.cuda.set_device(local_rank)
    require_native_dependencies()
    # vLLM and its CUDA adapters must load only after this rank selects its device.
    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.kernel import KernelConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from .experts import NativeEPValidTokenTritonExperts
    from .transport import (
        NativeEPOptimizedPrepareAndFinalize,
        mark_current_workspace_unhealthy,
        require_current_workspace_healthy,
    )

    device = torch.device("cuda", local_rank)
    mode = CUDAGraphMode.FULL_DECODE_ONLY if graph else CUDAGraphMode.NONE
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=1,
            data_parallel_size=world,
            data_parallel_size_local=world,
            data_parallel_rank=rank,
            data_parallel_rank_local=local_rank,
            enable_expert_parallel=True,
            all2all_backend="deepep_low_latency",
            expert_placement_strategy="linear",
            distributed_executor_backend="mp",
            disable_custom_all_reduce=True,
            worker_cls="nuxs.inference.deepep.worker.NativeEPOptimizedWorker",
            is_moe_model=True,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=MAX_ROWS_PER_REQUEST,
            is_encoder_decoder=False,
            max_num_batched_tokens=MAX_ROWS_PER_REQUEST,
            max_num_seqs=MAX_REQUESTS,
        ),
        compilation_config=CompilationConfig(cudagraph_mode=mode, cudagraph_capture_sizes=[tokens] if graph else []),
        device_config=DeviceConfig(device="cuda"),
        kernel_config=KernelConfig(moe_backend="triton"),
    )
    semantics = NullExpertConfig(
        NUM_EXPERTS,
        NULL_SLOTS,
        TOP_K,
        shared_expert_mode="sigmoid_gated_additive" if shared_factory is not None else "absent",
        activation=profile.activation,
    )
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, timeout=timedelta(seconds=180))
    if requests is not None:
        local = torch.tensor((requests, tokens, GATED_ACTIVATIONS.index(profile.activation)), device=device)
        metadata = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(metadata, local)
        if any(not torch.equal(peer, local) for peer in metadata):
            dist.destroy_process_group()
            raise ValueError("Every rank must supply the same request count, rows per request and gated activation")
    with set_current_vllm_config(config), torch.device(device):
        # Torchrun already establishes the across-DP world; native TP1 workers
        # each have model-parallel world=1 before vLLM flattens DP into EP.
        init_distributed_environment(world_size=1, rank=0, local_rank=local_rank)
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        init_workspace_manager(device)
        shared_layer = shared_factory(device).eval() if shared_factory is not None else None
        layer = FusedMoEFactory(
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            params_dtype=torch.bfloat16,
            prefix="model.layers.0.experts",
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
            )
            if fp8
            else None,
            custom_routing_function=make_deepep_routing_function(semantics),
            shared_experts=shared_layer,
            tp_size=1,
            dp_size=world,
            pcp_size=1,
        )
        method = layer.routed_experts.quant_method
        if method.moe_kernel is not None:
            raise RuntimeError("Native factory initialized the MoE kernel before weight loading")
        install_before_load(
            method,
            profile=profile,
            runner=layer if shared_layer is not None else None,
            compilation=config.compilation_config,
        )
        _load_weights(layer, weights, rank=rank, world=world, fp8=fp8)
        method.process_weights_after_loading(layer.routed_experts)
        kernel = method.moe_kernel
        if kernel is None or not isinstance(kernel.prepare_finalize, NativeEPOptimizedPrepareAndFinalize):
            raise RuntimeError("Native layer did not install the optimized DeepEP transport")
        if type(kernel.fused_experts) is not NativeEPValidTokenTritonExperts:
            raise RuntimeError("Native layer did not install valid-token Triton experts")
        if kernel.fused_experts.gated_activation != profile.activation:
            raise RuntimeError("Native layer installed a different gated activation")
        layer.maybe_init_modular_kernel()  # Native runner must keep the internally owned kernel.
        if method.moe_kernel is not kernel:
            raise RuntimeError("Native runner replaced the internally owned MoE kernel")
        config.compilation_config.resolve_cudagraph_mode_and_sizes(
            AttentionCGSupport.ALWAYS, None, tensor_parallel_size=1
        )
        across_dp = torch.full((world,), tokens, dtype=torch.int32, device="cpu")

        def forward(
            x: torch.Tensor, logits: torch.Tensor, num_tokens_across_dp: torch.Tensor = across_dp
        ) -> torch.Tensor:
            require_current_workspace_healthy()
            with set_forward_context(
                None,
                config,
                num_tokens=x.shape[0],
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE,
            ):
                return layer(x, logits)

        try:
            result = execute(
                forward,
                semantics=semantics,
                shared_layer=shared_layer,
                transport=kernel.prepare_finalize,
            )
        except BaseException as error:
            mark_current_workspace_unhealthy(f"native layer lifecycle failed: {type(error).__name__}")
            raise  # Unknown partial native work stays quarantined until process abort.
        else:
            torch.cuda.synchronize()
            dist.barrier()
            config.compilation_config.static_forward_context.clear()
            config.compilation_config.static_all_moe_layers.clear()
            layer = kernel = method = None
            reset_workspace_manager()
            # Native group owner destroys its own cached Buffer before process groups.
            cleanup_dist_env_and_memory()
    return result
