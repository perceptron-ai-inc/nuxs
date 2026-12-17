"""Opt-in native lane; requested but unavailable is a failure, not a pass."""

import os
from dataclasses import replace

import pytest
import torch

from nuxs.contract import GATED_ACTIVATIONS, UnsupportedProfileError
from nuxs.inference._ep_bundle import INTERMEDIATE_SIZE
from nuxs.inference.deepep import DeepEPProfile, install_before_load, require_native_dependencies
from nuxs.reference import gated_activation
from nuxs.weights import FP8_BLOCK_SIZE

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(os.environ.get("NULL_EXPERT_DEEPEP_NATIVE") != "1", reason="native lane not selected"),
]


@pytest.mark.parametrize("name", GATED_ACTIVATIONS)
def test_actual_cuda_activation_quantizer_and_poisoned_suffix(name):
    # Only import vLLM and its kernels once the opt-in GPU lane is running.
    require_native_dependencies()
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    from nuxs.inference.deepep.experts import (
        activate_valid_expert_tokens,
        quantize_valid_expert_tokens,
    )

    torch.manual_seed(42)
    capacity = 17
    # Exercise both sides of the four-CTA stride as well as idle and full experts.
    counts_cpu = [0, 1, 4, 5, 16, 17]
    counts = torch.tensor(counts_cpu, dtype=torch.int32, device="cuda")
    expert_rows = (len(counts_cpu), capacity)
    packed = torch.randn((*expert_rows, 2 * INTERMEDIATE_SIZE), dtype=torch.bfloat16, device="cuda")
    if name.startswith("swiglu_oai"):
        # Values above the usual clamp distinguish the requested unclamped gate.
        packed[:, :, 0] = 10
        packed[:, :, INTERMEDIATE_SIZE] = 9
    for expert, count in enumerate(counts_cpu):
        packed[expert, count:] = float("nan")
    # Unused rows must retain their sentinels, even if the computed value would be zero.
    activation = torch.full((*expert_rows, INTERMEDIATE_SIZE), float("nan"), dtype=torch.bfloat16, device="cuda")
    quantized = torch.empty_like(activation, dtype=torch.float8_e4m3fn)
    quantized.view(torch.uint8).fill_(255)
    scales = torch.full(
        (*expert_rows, INTERMEDIATE_SIZE // FP8_BLOCK_SIZE), float("nan"), dtype=torch.float32, device="cuda"
    )
    activate_valid_expert_tokens(packed, counts, out=activation, activation=name)
    quantize_valid_expert_tokens(activation, counts, out=quantized, out_scales=scales)
    for expert, count in enumerate(counts_cpu):
        if count:
            original = packed[expert, :count].contiguous()
            actual = activation[expert, :count]
            if name == "swiglu":
                expected = torch.empty_like(actual)
                torch.ops._C.silu_and_mul(expected, original)
                assert torch.equal(actual, expected)
            else:
                gate, up = original.chunk(2, dim=-1)
                expected = gated_activation(gate, up, name)
                torch.testing.assert_close(actual, expected, rtol=0.016, atol=1e-6)
            # Compare the exact FP8 bytes against the SDK after the BF16 store, not a fused FP32 gate.
            expected_q, expected_s = per_token_group_quant_fp8(actual, FP8_BLOCK_SIZE, use_ue8m0=False)
            assert torch.equal(quantized[expert, :count].view(torch.uint8), expected_q.view(torch.uint8))
            assert torch.equal(scales[expert, :count], expected_s)
            assert torch.isfinite(activation[expert, :count]).all()
        assert torch.isnan(activation[expert, count:]).all()
        assert (quantized[expert, count:].view(torch.uint8) == 255).all()
        assert torch.isnan(scales[expert, count:]).all()
    # Empty-to-active and active-to-empty reuse never exposes suffix poison.
    counts.fill_(capacity)
    packed.zero_()
    activate_valid_expert_tokens(packed, counts, out=activation, activation=name)
    quantize_valid_expert_tokens(activation, counts, out=quantized, out_scales=scales)
    assert (quantized.float() == 0).all()
    _, zero_scales = per_token_group_quant_fp8(
        activation.reshape(-1, INTERMEDIATE_SIZE), FP8_BLOCK_SIZE, use_ue8m0=False
    )
    assert torch.equal(scales, zero_scales.reshape_as(scales))


def test_native_dispatch_rejects_overlapping_storage():
    # The native transport calls the CUDA entry point directly, bypassing the standalone helper.
    require_native_dependencies()
    from nuxs.inference.deepep.dispatch import unique_dispatch_ids_triton

    backing = torch.empty(17, device="cuda", dtype=torch.int64)
    with pytest.raises(ValueError, match="dispatch output must not alias original combine IDs"):
        unique_dispatch_ids_triton(backing[:16].view(2, 8), backing[1:].view(2, 8))


@pytest.mark.parametrize("quantization", ["bf16", "e4m3_block128"])
def test_profile_rejects_wrong_native_method_before_changing_sdk_hooks(quantization):
    require_native_dependencies()
    from vllm.config import CompilationConfig, CUDAGraphMode
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    wrong_type = Fp8MoEMethod if quantization == "bf16" else UnquantizedFusedMoEMethod
    # Method admission comes before the SDK needs any loaded state.
    method = object.__new__(wrong_type)
    compilation = CompilationConfig(cudagraph_mode=CUDAGraphMode.NONE)
    postprocess = method.process_weights_after_loading
    resolve = compilation.resolve_cudagraph_mode_and_sizes
    with pytest.raises(UnsupportedProfileError, match=f"DeepEP {quantization} requires native"):
        install_before_load(method, profile=DeepEPProfile(2, quantization=quantization), compilation=compilation)
    assert method.process_weights_after_loading == postprocess
    assert compilation.resolve_cudagraph_mode_and_sizes == resolve


@pytest.mark.parametrize(("requested", "loaded"), [(2, 8), (8, 2)])
def test_wrong_ep_size_preserves_native_kernel_and_load_hook(requested, loaded):
    require_native_dependencies()
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import BatchedTritonExperts
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
    from vllm.model_executor.layers.fused_moe.prepare_finalize import BatchedPrepareAndFinalize
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

    profile = DeepEPProfile(requested)
    parallel = replace(FusedMoEParallelConfig.make_no_parallel(), dp_size=loaded, ep_size=loaded, use_ep=True)
    local = profile.num_experts // loaded
    config = FusedMoEConfig(
        num_experts=profile.num_experts,
        experts_per_token=profile.top_k,
        hidden_dim=profile.hidden_size,
        intermediate_size=profile.intermediate_size,
        num_local_experts=local,
        num_logical_experts=profile.num_experts,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Custom,
        moe_parallel_config=parallel,
        in_dtype=profile.dtype,
    )
    # The SDK's batched transport needs no process group. Reject the topology
    # before touching either half of the kernel or requiring a DeepEP buffer.
    transport = BatchedPrepareAndFinalize(8, local, loaded, 0)
    experts = BatchedTritonExperts(config, FusedMoEQuantConfig.make(), 8, loaded)
    kernel = FusedMoEKernel(transport, experts)
    method = object.__new__(UnquantizedFusedMoEMethod)
    method.moe_kernel = None
    install_before_load(method, profile=profile)
    hook = method.process_weights_after_loading
    with pytest.raises(UnsupportedProfileError, match="TP/DP/EP"):
        install_before_load(method, profile=DeepEPProfile(loaded))
    method.moe_kernel = kernel
    with pytest.raises(UnsupportedProfileError, match="TP/DP/EP"):
        install_before_load(method, profile=profile)
    assert method.process_weights_after_loading is hook
    assert method.moe_kernel is kernel
    assert kernel.prepare_finalize is transport
    assert kernel.fused_experts is experts
