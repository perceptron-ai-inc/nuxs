"""Opt-in real CUDA lane. Unavailable requested prerequisites are BLOCKED failures."""

import importlib
import inspect
import json
import os
from dataclasses import replace

import pytest
import torch

from nuxs.contract import (
    GATED_ACTIVATIONS,
    NullExpertConfig,
    UnsupportedProfileError,
    to_execution_routes,
)
from nuxs.inference.local import ActivationPath, _load_native, prepare_local
from nuxs.inference.local.persistent_gemm import _persistent_source
from nuxs.inference.local.vllm import prepare_vllm_layer
from nuxs.reference import gated_activation, gated_experts, route_reference
from nuxs.routing import route
from nuxs.tolerance import compare_bf16

pytestmark = [pytest.mark.integration, pytest.mark.cuda]

# Pin the stock quantizer's ABI independently of the implementation under test.
_NATIVE_BLOCK = 128


@pytest.fixture(scope="module")
def runtime():
    if os.environ.get("NULL_EXPERT_RUN_CUDA") != "1":
        pytest.skip("native lane not selected; set NULL_EXPERT_RUN_CUDA=1")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.fail("BLOCKED: an existing SM90 CUDA allocation is required")
    try:
        native, ops, quant = _load_native()
        kernels = importlib.import_module("nuxs.inference.local.kernels")
    except Exception as exc:  # noqa: BLE001 - Fail the opted-in lane for any native load failure.
        pytest.fail(f"BLOCKED: native vLLM 0.27.1/Triton runtime unavailable: {exc}")
    return native, ops, quant, kernels


@pytest.fixture
def vllm_single_rank(runtime, tmp_path):  # noqa: ARG001 - require the CUDA opt-in before native imports
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    assert not torch.distributed.is_initialized(), "this local integration test owns its singleton groups"
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=torch.cuda.current_device(),
            distributed_init_method=f"file://{tmp_path / 'native-singleton-rendezvous'}",
        )
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        try:
            yield
        finally:
            torch.cuda.synchronize()
            destroy_model_parallel()
            destroy_distributed_environment()


def assert_numerical_gate(actual, reference):
    result = compare_bf16(actual, reference)
    assert result.passed, result
    torch.testing.assert_close(actual.float(), reference.float(), rtol=0.03, atol=2e-3)


def synthetic(t, fp8=False):
    torch.manual_seed(42)
    cfg = NullExpertConfig(8, 8, 8)
    x = torch.randn(t, 256, device="cuda", dtype=torch.bfloat16) * 0.125
    up = torch.randn(8, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.03125
    down = torch.randn(8, 256, 128, device="cuda", dtype=torch.bfloat16) * 0.03125
    # Widely separated logits keep this a compute test, not a near-tie router claim.
    logits = torch.arange(8, 0, -1, device="cuda", dtype=torch.float32).expand(t, 8).clone()
    null = torch.full((t, 1), -4.0, device="cuda")
    null[1::3] = 4.5
    null[2::3] = 20.0
    logits = torch.cat((logits, null), dim=1)
    scales = {}
    if fp8:
        # Amplify small weights for E4M3, then undo the exact power-of-two shift with the scales.
        multiplier = 2**7
        up = (up.float() * multiplier).to(torch.float8_e4m3fn)
        down = (down.float() * multiplier).to(torch.float8_e4m3fn)
        scales = {
            "up_scales": torch.full((8, 2, 2), 1 / multiplier, device="cuda"),
            "down_scales": torch.full((8, 2, 1), 1 / multiplier, device="cuda"),
        }
    return cfg, x, up.contiguous(), down.contiguous(), logits, scales


def assert_native_scale_bits(q, scales, reference_q, reference_scales):
    torch.testing.assert_close(q.view(torch.uint8), reference_q.view(torch.uint8), rtol=0, atol=0)
    for classify in (torch.isfinite, torch.isnan, torch.isposinf, torch.isneginf):
        torch.testing.assert_close(classify(scales), classify(reference_scales), rtol=0, atol=0)
    finite = reference_scales.isfinite()
    torch.testing.assert_close(
        scales.view(torch.int32)[finite], reference_scales.view(torch.int32)[finite], rtol=0, atol=0
    )


@pytest.mark.parametrize("width", [128, 384, 512, 640])
@pytest.mark.parametrize("poison", [float("nan"), float("inf"), -float("inf"), 12345.0])
def test_public_fp8_producer_matches_real_native_quantizer(runtime, width, poison):
    k = runtime[3]
    positions = torch.arange(3 * 3 * 2 * width, device="cuda", dtype=torch.float32)
    activation = ((positions.remainder(257) - 128) / 16).to(torch.bfloat16).reshape(3, 3, 2 * width)
    # Rounding SiLU before multiplying gives 0.453125 -> E4M3 224 at scale 2**-9; one product rounding gives 240.
    activation[0, 0, :_NATIVE_BLOCK] = 255 / 256
    activation[0, 0, width : width + _NATIVE_BLOCK] = 5 / 8
    ids = torch.tensor([[0, -1, 1], [-1, 1, 0], [-1, -1, -1]], device="cuda", dtype=torch.int32)
    expert_map = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    null_rows = ids.flatten() < 0
    activation[ids < 0] = poison
    staged = torch.empty((9, width), device="cuda", dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(staged, activation.reshape(9, 2 * width))
    staged[null_rows] = 0
    local_staged = torch.full_like(staged, float("nan"))
    k.local_gated_activation_valid_routes(activation, local_staged, topk_ids=ids, expert_map=expert_map)
    torch.testing.assert_close(local_staged.view(torch.int16), staged.view(torch.int16), rtol=0, atol=0)
    expected_q = torch.empty_like(staged, dtype=torch.float8_e4m3fn)
    expected_s = torch.empty((9, width // _NATIVE_BLOCK), device="cuda", dtype=torch.float32)
    # Explicitly invokes CUDA, with power2 mode; no mocked predicate/Triton reference fallback.
    torch.ops._C.per_token_group_fp8_quant(
        staged, expected_q, expected_s, _NATIVE_BLOCK, 1e-10, -448.0, 448.0, True, False, False
    )
    actual = k.local_gated_activation_per_block_quant_valid_routes(activation, topk_ids=ids, expert_map=expert_map)
    assert_native_scale_bits(*actual, expected_q, expected_s)
    assert actual[1][0, 0].item() == 2.0**-9
    assert torch.equal(actual[0][0, :_NATIVE_BLOCK].float(), torch.full((_NATIVE_BLOCK,), 224.0, device="cuda"))
    assert torch.count_nonzero(actual[0].float()[null_rows]) == 0
    torch.testing.assert_close(actual[1][null_rows], torch.full_like(actual[1][null_rows], 2.0**-33), rtol=0, atol=0)
    # Private storage is a separate no-read contract, not a zero-filled public result.
    private_q = torch.full_like(expected_q, 16)
    private_s = torch.full_like(expected_s, -123)
    k._gated_activation_per_block_quant_routes(
        activation,
        topk_ids=ids,
        expert_map=expert_map,
        path=ActivationPath.FP8_ROUTE_GRID,
        store_nulls=False,
        output=private_q,
        scales=private_s,
        activation="swiglu",
    )
    private_null_values = private_q.float()[null_rows]
    torch.testing.assert_close(private_null_values, torch.full_like(private_null_values, 16), rtol=0, atol=0)
    torch.testing.assert_close(private_s[null_rows], torch.full_like(private_s[null_rows], -123), rtol=0, atol=0)
    assert_native_scale_bits(
        private_q.view(torch.uint8)[~null_rows].contiguous(),
        private_s[~null_rows].contiguous(),
        expected_q.view(torch.uint8)[~null_rows].contiguous(),
        expected_s[~null_rows].contiguous(),
    )


def test_input_quantizer_and_shared_combine_native_boundaries(runtime):
    k = runtime[3]
    torch.manual_seed(42)
    x = torch.randn((17, 256), device="cuda", dtype=torch.bfloat16)
    # The zero row isolates the scale floor from the normal absmax calculation.
    x[0] = 0
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((17, 2), device="cuda")
    k.quantize_input(x, q, scales)
    native_q, native_s = torch.empty_like(q), torch.empty_like(scales)
    torch.ops._C.per_token_group_fp8_quant(
        x, native_q, native_s, _NATIVE_BLOCK, 1e-10, -448.0, 448.0, True, False, False
    )
    assert_native_scale_bits(q, scales, native_q, native_s)
    routed, shared = torch.randn_like(x), torch.randn_like(x)
    gate = torch.sigmoid(torch.randn(17, 1, device="cuda", dtype=torch.bfloat16))
    expected = (gate * shared) + routed
    torch.testing.assert_close(k.local_gated_shared_combine(routed, shared, gate), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="CUDA device"):
        k.local_gated_shared_combine(routed, shared, gate.cpu())
    with pytest.raises(ValueError, match=r"gate \[tokens, 1\]"):
        k.local_gated_shared_combine(routed, shared, gate.flatten())
    noncontiguous = torch.empty_like(routed.T, memory_format=torch.contiguous_format).T
    with pytest.raises(ValueError, match="combine output must be contiguous"):
        k.local_gated_shared_combine(routed, shared, gate, output=noncontiguous)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.usefixtures("runtime")
def test_prepared_shared_combine_uses_fixed_output(gated):
    cfg, x, up, down, logits, _ = synthetic(8)
    cfg = replace(cfg, shared_expert_mode="sigmoid_gated_additive" if gated else "ungated_additive")
    executor = prepare_local(cfg, up, down, num_tokens=x.shape[0])
    shared = torch.randn_like(x)
    gate = torch.sigmoid(torch.randn(x.shape[0], 1, dtype=x.dtype, device=x.device))
    with pytest.raises(UnsupportedProfileError, match="gate"):
        executor(x, logits, shared_output=shared, shared_gate=None if gated else gate)
    output = executor(x, logits, shared_output=shared, shared_gate=gate if gated else None)
    # A numerically correct fresh allocation would still break graph replay's output address.
    assert output is executor.combined
    expected = (gate * shared if gated else shared) + executor.output
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("activation", GATED_ACTIVATIONS)
@pytest.mark.parametrize("t", [1, 8, 32, 129, 4096])
@pytest.mark.usefixtures("runtime")
def test_real_bf16_layer_against_literal_reference(t, activation):
    cfg, x, up, down, logits, _scales = synthetic(t)
    cfg = replace(cfg, activation=activation)
    executor = prepare_local(cfg, up, down, num_tokens=t)
    output = executor(x, logits).clone()
    routes = route_reference(logits, cfg)
    expected = gated_experts(x, up, down, routes, cfg.num_real_experts, activation=activation)
    # Atomic decode intentionally keeps the source's FP32 accumulation boundary.
    assert_numerical_gate(output, expected)
    assert torch.count_nonzero(output[2::3]) == 0
    receipt = json.loads(json.dumps(executor.receipt))
    assert receipt["fp8"] is False
    assert receipt["activation"] == activation
    assert receipt["gemm1"] == executor.paths.gemm1
    assert receipt["native_gemm_config"] == executor.native_config
    assert not executor.paths.persistent_mm1_eligible
    assert not executor.paths.persistent_mm2_eligible


@pytest.mark.parametrize("activation", GATED_ACTIVATIONS)
@pytest.mark.parametrize("t", [8, 4096])
@pytest.mark.usefixtures("runtime")
def test_prepared_fp8_gates_against_native_quantizer(t, activation):
    cfg, x, up, down, logits, scales = synthetic(t, fp8=True)
    cfg = replace(cfg, activation=activation)
    # Exactly representable inputs and identity projections isolate the gate on both FP8 grids.
    x[:, :128] = x.new_tensor([-2, -1, -0.5, 0, 0.25, 1.5, 2, 8]).repeat(16)
    x[:, 128:] = x.new_tensor([1, 0.5, -2, -1, 0.25, 1, 0.5, 2]).repeat(16)
    up.copy_(torch.eye(256, device=x.device))
    down.copy_(torch.eye(256, 128, device=x.device))
    for scale in scales.values():
        scale.fill_(1)
    logits[:, -1] = 7.5  # Only expert zero is real; the other seven slots are null.
    logits[2::3, -1] = 20
    executor = prepare_local(cfg, up, down, num_tokens=t, **scales)
    executor.mm1.fill_(float("nan"))
    executor.activated.fill_(float("nan"))
    executor.activation_scales.fill_(float("nan"))
    actual = executor(x, logits)

    staged = gated_activation(x[:, :128], x[:, 128:], activation)
    q = torch.empty_like(staged, dtype=torch.float8_e4m3fn)
    s = torch.empty((t, 1), device=x.device)
    torch.ops._C.per_token_group_fp8_quant(staged, q, s, _NATIVE_BLOCK, 1e-10, -448.0, 448.0, True, False, False)
    expected = torch.zeros_like(x)
    expected[:, :128] = q.float() * s
    expected[2::3] = 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def native_snapshot(runtime, cfg, x, up, down, logits, scales):
    fp8_utils = importlib.import_module("vllm.model_executor.layers.quantization.utils.fp8_utils")
    if not fp8_utils.is_deep_gemm_e8m0_used():
        pytest.fail("BLOCKED: native FP8 snapshot requires usable DeepGEMM E8M0 mode before import")
    native, _, quant, _ = runtime
    # Exact expert execution requires identical route bits; literal routing has a separate numerical gate.
    routes = route(logits, cfg, backend="triton")
    ids = routes.expert_ids.clamp_max(cfg.num_real_experts).to(torch.int32)
    expert_map = torch.cat(
        (
            torch.arange(cfg.num_real_experts, device="cuda", dtype=torch.int32),
            torch.tensor([-1], device="cuda", dtype=torch.int32),
        )
    )
    qconfig = quant.fp8_w8a8_moe_quant_config(
        scales["up_scales"], scales["down_scales"], block_shape=[_NATIVE_BLOCK, _NATIVE_BLOCK]
    )
    return native.fused_experts(
        x,
        up,
        down,
        routes.weights,
        ids,
        global_num_experts=cfg.num_real_experts + 1,
        expert_map=expert_map,
        quant_config=qconfig,
    )


@pytest.mark.parametrize("t", [8, 4096])
def test_fp8_weighted_gemm_and_sum_match_native_with_identical_routes(runtime, t):
    native, ops, _, k = runtime
    cfg, x, up, down, logits, scales = synthetic(t, fp8=True)
    selected = route(logits, cfg, backend="triton")
    literal = route_reference(logits, cfg)
    torch.testing.assert_close(selected.expert_ids.long(), literal.expert_ids, rtol=0, atol=0)
    torch.testing.assert_close(selected.weights, literal.weights, rtol=3e-5, atol=3e-6)
    routes = to_execution_routes(selected, cfg.num_real_experts)
    ids, weights = routes.expert_ids.to(torch.int32), routes.weights
    executor = prepare_local(cfg, up, down, num_tokens=t, **scales)
    executor._align(ids)
    activation = x[:, : executor.f].repeat_interleave(cfg.top_k, dim=0).contiguous()
    source = torch.empty_like(activation, dtype=torch.float8_e4m3fn)
    source_scales = torch.empty((ids.numel(), executor.f // _NATIVE_BLOCK), device="cuda")
    torch.ops._C.per_token_group_fp8_quant(
        activation, source, source_scales, _NATIVE_BLOCK, 1e-10, -448.0, 448.0, True, False, False
    )
    # Native reduction sees zero padding; the route-aware reduction must ignore stale padding altogether.
    actual = torch.full_like(executor.mm2, float("nan"))
    expected = torch.zeros_like(actual)
    executor._gemm(source, down, actual, source_scales, scales["down_scales"], weights, ids, top_k=1)
    native.invoke_fused_moe_triton_kernel(
        source,
        down,
        expected,
        source_scales,
        scales["down_scales"],
        weights,
        executor.sorted_ids,
        executor.expert_ids,
        executor.live_padded,
        True,
        1,
        executor.native_config,
        compute_type=k.tl.bfloat16,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=[_NATIVE_BLOCK, _NATIVE_BLOCK],
        B_bias=None,
    )
    torch.testing.assert_close(actual[ids >= 0], expected[ids >= 0], rtol=0, atol=0)
    local_sum, native_sum = torch.empty_like(x), torch.empty_like(x)
    k.local_moe_sum_valid_routes(actual, local_sum, topk_ids=ids, expert_map=executor.expert_map)
    ops.moe_sum(expected, native_sum)
    torch.testing.assert_close(local_sum, native_sum, rtol=0, atol=0)


def test_persistent_launch_rejects_changed_live_route_guard(runtime):
    # At the live boundary a one-character change would admit the first stale block.
    source = inspect.getsource(runtime[0].fused_moe_kernel.fn)
    assert _persistent_source(source) is not None
    changed = source.replace(">= num_tokens_post_padded:", "> num_tokens_post_padded:")
    assert _persistent_source(changed) is None


@pytest.mark.parametrize("t", [8, 4096])
def test_real_fp8_native_snapshot_and_no_global_mutation(runtime, t):
    fp8_utils = importlib.import_module("vllm.model_executor.layers.quantization.utils.fp8_utils")
    if not fp8_utils.is_deep_gemm_e8m0_used():
        pytest.fail(
            "BLOCKED: FP8 native snapshot requires VLLM_USE_DEEP_GEMM=1, "
            "VLLM_USE_DEEP_GEMM_E8M0=1 and usable native DeepGEMM"
        )
    cfg, x, up, down, logits, scales = synthetic(t, fp8=True)
    # The persistent launcher must not replace the SDK's kernel for other layers.
    original_kernel = runtime[0].fused_moe_kernel
    executor = prepare_local(cfg, up, down, num_tokens=t, **scales)
    actual = executor(x, logits).clone()
    expected = native_snapshot(runtime, cfg, x, up, down, logits, scales)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert runtime[0].fused_moe_kernel is original_kernel
    assert executor.paths.persistent_mm2_eligible == (t * cfg.top_k >= 32768)


@pytest.mark.parametrize("fp8", [False, True])
def test_graph_replay_changing_routes_with_poisoned_suffix(runtime, fp8):
    cfg, x, up, down, logits, scales = synthetic(4096, fp8=fp8)
    executor = prepare_local(cfg, up, down, num_tokens=x.shape[0], **scales)
    global tl  # noqa: PLW0603 - Triton resolves this name when compiling the test kernel.
    import triton
    import triton.language as tl

    # Poison the unused suffix on device so the capture cannot freeze a host-read live count.
    @triton.jit
    def poison_suffix(
        sorted_ptr,
        expert_ptr,
        live_ptr,
        capacity: tl.constexpr,
        block_m: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = tl.load(live_ptr)
        tl.store(sorted_ptr + offsets, 2147483647, mask=(offsets >= live) & (offsets < capacity))
        tl.store(
            expert_ptr + offsets,
            2147483647,
            mask=(offsets >= tl.cdiv(live, block_m)) & (offsets < tl.cdiv(capacity, block_m)),
        )

    original_align = executor._align

    def align_then_poison(ids):
        original_align(ids)
        poison_suffix[((executor.sorted_ids.numel() + 255) // 256,)](
            executor.sorted_ids,
            executor.expert_ids,
            executor.live_padded,
            executor.sorted_ids.numel(),
            executor.block_m,
            BLOCK=256,
        )

    # Test-only poison insertion. No numerical/native operation is replaced.
    executor._align = align_then_poison
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            executor(x, logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = executor(x, logits)
    for null_logit in [20.0, -20.0, 4.5, 20.0]:
        logits[:, -1].fill_(null_logit)
        executor.mm1.fill_(float("nan"))
        executor.mm2.fill_(float("nan"))
        executor.activated.fill_(float("nan"))
        if fp8:
            executor.activation_scales.fill_(float("nan"))
        graph.replay()
        actual = captured.clone()
        if null_logit == 20.0:
            assert torch.count_nonzero(actual) == 0
        elif fp8:
            expected = native_snapshot(runtime, cfg, x, up, down, logits, scales)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            expected = gated_experts(x, up, down, route_reference(logits, cfg), cfg.num_real_experts)
            assert_numerical_gate(actual, expected)
    del graph


@pytest.mark.parametrize("t", [8, 129, 4096])
@pytest.mark.usefixtures("runtime")
def test_alignment_conserves_real_zero_score_routes(t):
    cfg, _, up, down, _, _ = synthetic(t)
    executor = prepare_local(cfg, up, down, num_tokens=t)
    ids = torch.arange(8, device="cuda", dtype=torch.int32).expand(t, 8).clone()
    ids[::2, 4:] = -1
    executor._align(ids)
    live = int(executor.live_padded.item())
    sorted_ids = executor.sorted_ids[:live].cpu()
    experts = executor.expert_ids[: live // executor.block_m].cpu().repeat_interleave(executor.block_m)
    real = sorted_ids < ids.numel()
    torch.testing.assert_close(
        torch.sort(sorted_ids[real]).values, torch.nonzero(ids.cpu().flatten() >= 0).flatten().to(torch.int32)
    )
    torch.testing.assert_close(experts[real], ids.cpu().flatten()[sorted_ids[real].long()])
    # Score zero changes no ownership: alignment has no score input.
    ids.fill_(-1)
    executor._align(ids)
    assert executor.live_padded.item() == 0


@pytest.mark.parametrize(
    ("fp8", "activation"), [(False, "swiglu"), (True, "swiglu"), (False, "geglu"), (False, "swiglu-tanh")]
)
@pytest.mark.usefixtures("vllm_single_rank")
def test_actual_vllm_post_load_layer_and_weight_transfer(runtime, fp8, activation):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    cfg, x, up, down, _, scales = synthetic(129, fp8=fp8)
    cfg = replace(cfg, activation=activation)
    if fp8:
        from vllm.model_executor.layers.quantization.fp8 import Fp8Config
        from vllm.model_executor.layers.quantization.utils.fp8_utils import is_deep_gemm_e8m0_used

        if not is_deep_gemm_e8m0_used():
            pytest.fail("BLOCKED: native per-layer FP8 requires usable E8M0 mode")
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[_NATIVE_BLOCK, _NATIVE_BLOCK],
        )
    else:
        quant_config = None
    parallel = FusedMoEParallelConfig.make_no_parallel()
    native_cfg = FusedMoEConfig(
        num_experts=8,
        experts_per_token=8,
        hidden_dim=256,
        intermediate_size=128,
        num_local_experts=8,
        num_logical_experts=8,
        activation=MoEActivation.GELU_TANH if activation == "geglu" else MoEActivation.SILU,
        device=torch.device("cuda"),
        routing_method=RoutingMethodType.RenormalizeNaive,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        moe_backend="triton",
        max_num_tokens=x.shape[0],
    )
    original_apply = importlib.import_module(
        "vllm.model_executor.layers.fused_moe.experts.triton_moe"
    ).TritonExperts.apply
    with set_current_vllm_config(VllmConfig()):
        with torch.device("cuda"):
            manager = ExpertMapManager(
                max_num_batched_tokens=x.shape[0],
                top_k=8,
                global_num_experts=8,
                num_redundant_experts=0,
                num_expert_group=None,
                moe_parallel_config=parallel,
                placement_strategy="linear",
                enable_eplb=False,
                num_fused_shared_experts=0,
                rocm_aiter_enabled=False,
            )
            layer = RoutedExperts("synthetic.local", torch.bfloat16, native_cfg, quant_config, manager)
        for e in range(8):
            assert layer.weight_loader(layer.w13_weight, up[e, :128], "weight", "w1", e, return_success=True)
            assert layer.weight_loader(layer.w13_weight, up[e, 128:], "weight", "w3", e, return_success=True)
            assert layer.weight_loader(layer.w2_weight, down[e], "weight", "w2", e, return_success=True)
        torch.testing.assert_close(layer.w13_weight.float(), up.float(), rtol=0, atol=0)
        torch.testing.assert_close(layer.w2_weight.float(), down.float(), rtol=0, atol=0)
        if fp8:
            scale_name = layer.quant_method.weight_scale_name
            getattr(layer, f"w13_{scale_name}").data.copy_(scales["up_scales"])
            getattr(layer, f"w2_{scale_name}").data.copy_(scales["down_scales"])
        layer.quant_method.process_weights_after_loading(layer)
        router_weight = torch.randn(9, 256, device="cuda", dtype=torch.bfloat16) * 0.03125
        # Attaching the adapter must not register parameters, move the banks, or patch TritonExperts.
        state_keys = tuple(layer.state_dict())
        native_pointers = (layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr())
        with pytest.raises(UnsupportedProfileError, match="does not match"):
            prepare_vllm_layer(layer, replace(cfg, activation="glu"), router_weight, num_tokens=x.shape[0])
        adapter = prepare_vllm_layer(layer, cfg, router_weight, num_tokens=x.shape[0])
        assert json.loads(json.dumps(adapter.receipt)) == {
            **adapter.executor.receipt,
            **adapter.router.receipt,
            "integration": "explicit_per_layer_post_load",
            "online_weight_sync": "unsupported",
        }
        actual = adapter(x).clone()
        logits = adapter.router(x)
        if fp8:
            expected = native_snapshot(
                runtime,
                cfg,
                x,
                adapter.executor.up,
                adapter.executor.down,
                logits,
                {"up_scales": adapter.executor.up_scales, "down_scales": adapter.executor.down_scales},
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            expected = gated_experts(
                x, layer.w13_weight, layer.w2_weight, route_reference(logits, cfg), 8, activation=activation
            )
            assert_numerical_gate(actual, expected)
        assert tuple(layer.state_dict()) == state_keys
        assert (layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr()) == native_pointers
        assert (
            importlib.import_module("vllm.model_executor.layers.fused_moe.experts.triton_moe").TritonExperts.apply
            is original_apply
        )
        router_weight.add_(1)
        with pytest.raises(UnsupportedProfileError):
            adapter.assert_weights_unchanged()
