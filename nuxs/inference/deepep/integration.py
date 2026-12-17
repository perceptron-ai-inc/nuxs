# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Install DeepEP on each layer after vLLM 0.27.1 processes its weights.

Fp8MoEMethod and UnquantizedFusedMoEMethod create their kernels inside
process_weights_after_loading. The earlier factory call has no kernel to wrap,
and neither method accepts maybe_make_prepare_finalize. Run vLLM's weight
processor first, then extend that layer's kernel before warmup or capture.
Leave vLLM classes and other layers unchanged.

Graph support is resolved later by CompilationConfig.resolve_cudagraph_mode_and_sizes
(config/compilation.py:1368-1516). GPUModelRunner calls that instance method before
initializing dispatch keys (v1/worker/gpu_model_runner.py:7188-7201). Its per-instance
delegate below checks both the native return and stored mode before startup resumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

from ...contract import UnsupportedProfileError
from .shared import NativeEPAuxSharedExperts
from .transport import install_deepep

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from . import DeepEPProfile
    from .overlap import NativeSharedOverlapRunner


class _GraphModeResolver(Protocol):
    def __call__(
        self,
        min_cg_support: AttentionCGSupport,
        min_cg_attn_backend: str | None,
        uniform_decode_query_len: int = 1,
        use_v2_model_runner: bool = False,
        tensor_parallel_size: int = 1,
        kv_cache_config: KVCacheConfig | None = None,
        max_num_reqs: int | None = None,
        is_profiling: bool = False,
    ) -> CUDAGraphMode: ...


class _GraphResolverOwner(Protocol):
    resolve_cudagraph_mode_and_sizes: _GraphModeResolver


@dataclass(frozen=True, slots=True)
class _OptimizedGraphModeResolver:
    compilation: CompilationConfig
    requested: CUDAGraphMode
    delegate: _GraphModeResolver

    def __call__(
        self,
        min_cg_support: AttentionCGSupport,
        min_cg_attn_backend: str | None,
        uniform_decode_query_len: int = 1,
        use_v2_model_runner: bool = False,
        tensor_parallel_size: int = 1,
        kv_cache_config: KVCacheConfig | None = None,
        max_num_reqs: int | None = None,
        is_profiling: bool = False,
    ) -> CUDAGraphMode:
        resolved = self.delegate(
            min_cg_support,
            min_cg_attn_backend,
            uniform_decode_query_len,
            use_v2_model_runner=use_v2_model_runner,
            tensor_parallel_size=tensor_parallel_size,
            kv_cache_config=kv_cache_config,
            max_num_reqs=max_num_reqs,
            is_profiling=is_profiling,
        )
        if resolved is not self.requested or self.compilation.cudagraph_mode is not self.requested:
            raise ValueError(
                "optimized native EP graph mode changed: "
                f"requested={self.requested.name}, returned={resolved}, stored={self.compilation.cudagraph_mode}"
            )
        return resolved


def _install_deepep_graph_guard(compilation: CompilationConfig, requested: CUDAGraphMode) -> None:
    """Wrap only this startup config's resolver, before SDK attention setup.

    Requested NONE is an explicit no-graph profile, not permission to downgrade
    FULL_DECODE_ONLY. Eager qualification does not install this graph-only guard.
    Repeated layer construction must retain the original request and delegate.
    """
    boundary = cast("_GraphResolverOwner", compilation)
    resolver = boundary.resolve_cudagraph_mode_and_sizes
    if isinstance(resolver, _OptimizedGraphModeResolver):
        if resolver.requested is not requested:
            raise ValueError("optimized native EP graph request cannot change after installation")
        return
    boundary.resolve_cudagraph_mode_and_sizes = _OptimizedGraphModeResolver(compilation, requested, resolver)


class _WeightPostprocessor(Protocol):
    process_weights_after_loading: Callable[[nn.Module], None]


@dataclass(frozen=True, slots=True)
class _OptimizedWeightPostprocessor:
    method: FusedMoEMethodBase
    delegate: Callable[[nn.Module], None]
    weight_dtype: torch.dtype
    profile: DeepEPProfile
    runner: NativeSharedOverlapRunner | None = None

    def install(self) -> None:
        kernel = self.method.moe_kernel
        if kernel is None:
            raise RuntimeError("optimized native EP weight postprocessing did not create a native kernel")
        parallel = kernel.moe_config.moe_parallel_config
        self.profile.validate_loaded_parallelism(tp=parallel.tp_size, dp=parallel.dp_size, ep=parallel.ep_size)

        shared = None
        if self.runner is not None:
            source = self.runner.shared_experts
            if source is None:
                raise ValueError("optimized native EP requires the original gated shared wrapper")
            if self.runner.enable_dbo:
                raise ValueError("native auxiliary shared scheduling does not support DBO")
            # Validate before changing the native kernel or the runner.
            if source._moe_config is not self.runner.moe_config:
                raise ValueError("native shared configuration identity changed")
            shared = NativeEPAuxSharedExperts.from_native(source)
        install_deepep(kernel, weight_dtype=self.weight_dtype, activation=self.profile.activation)
        if self.runner is not None:
            assert shared is not None
            # SDK getter is read-only; a public assignment shadows it in nn.Module.
            self.runner._shared_experts = shared

    def __call__(self, layer: nn.Module) -> None:
        self.delegate(layer)
        self.install()


def install_deepep_before_load(
    method: FusedMoEMethodBase,
    *,
    profile: DeepEPProfile,
    runner: NativeSharedOverlapRunner | None = None,
    compilation: CompilationConfig | None = None,
) -> None:
    """Bind this quant method instance to the native loader and optional runner.

    When shared experts are configured, pass their actual MoERunner to retain
    the SDK stream and the checkpoint-owned gated module.
    """
    fp8 = profile.quantization == "e4m3_block128"
    expected = Fp8MoEMethod if fp8 else UnquantizedFusedMoEMethod
    if type(method) is not expected:
        raise UnsupportedProfileError(f"DeepEP {profile.quantization} requires native {expected.__name__}")
    boundary = cast("_WeightPostprocessor", method)
    hook = boundary.process_weights_after_loading
    if isinstance(hook, _OptimizedWeightPostprocessor):
        if hook.runner is not runner:
            raise ValueError("optimized native EP cannot change its original runner binding")
        if hook.profile.parallelism != profile.parallelism:
            raise UnsupportedProfileError("DeepEP cannot change TP/DP/EP after installation")
        if hook.profile.activation != profile.activation:
            raise ValueError("optimized native EP cannot change its installed gated activation")
    if compilation is not None:
        requested = CUDAGraphMode[profile.graph_mode]
        if compilation.cudagraph_mode is not requested:
            raise UnsupportedProfileError("compilation graph mode must match the admitted profile")
        _install_deepep_graph_guard(compilation, requested)
    elif profile.graph_mode != "NONE":
        raise UnsupportedProfileError("FULL_DECODE_ONLY requires the actual compilation config")
    if not isinstance(hook, _OptimizedWeightPostprocessor):
        weight_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
        hook = _OptimizedWeightPostprocessor(method, hook, weight_dtype, profile, runner)
    if method.moe_kernel is not None:
        hook.install()
    boundary.process_weights_after_loading = hook
