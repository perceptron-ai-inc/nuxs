# Adapted from the recovered real-row native adapter; native interfaces retain
# Copyright contributors to the vLLM project (Apache-2.0). DeepEP is MIT licensed.
"""Opt-in native GEMMs with device-count-aware intermediate processing.

Keep native MM1/MM2, loaded weights, scales and workspace ownership. Process
only received valid prefixes, without CPU count reads or full-capacity clears.
Counts are trusted native DeepEP metadata; this module neither clamps their
values nor invents a cross-rank capacity agreement.

FP8 follows installed vLLM 6e448d0ea's CUDA per_token_group_quant.cu: store the
activation as BF16 first; floor FP32 absmax at 1e-10; divide by 448; divide the
stored activation by that scale; saturate and convert to E4M3. The unchanged
installed CUDA quantizer remains the oracle for every gated activation.
"""

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
    BatchedTritonExperts,
    invoke_moe_batched_triton_kernel,
)
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
from vllm.model_executor.layers.fused_moe.utils import _resize_cache, normalize_batched_scales_shape
from vllm.triton_utils import tl, triton

from ...contract import GatedActivation
from ...weights import FP8_BLOCK_SIZE
from .._ep_bundle import HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_EXPERTS, TOP_K
from .._gated import gated_activation
from . import _EP_SIZES, _require_gated_activation

_GATE_UP_SIZE = 2 * INTERMEDIATE_SIZE
_SCALE_GROUPS = INTERMEDIATE_SIZE // FP8_BLOCK_SIZE


@triton.jit
# Triton infers pointer types.
def _activate_valid_rows(
    gate_up,  # noqa: ANN001
    counts,  # noqa: ANN001
    output,  # noqa: ANN001
    CAPACITY: tl.constexpr,
    HIDDEN: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    valid_rows = tl.load(counts + expert)
    columns = tl.arange(0, HIDDEN)
    # A fixed number of CTAs per expert walks only its valid rows. Capacity
    # affects addressing, never launch size or the number of processed rows.
    while row < valid_rows:
        offset = (expert.to(tl.int64) * CAPACITY + row.to(tl.int64)) * HIDDEN
        gate = tl.load(gate_up + 2 * offset + columns).to(tl.float32)
        up = tl.load(gate_up + 2 * offset + HIDDEN + columns).to(tl.float32)
        tl.store(output + offset + columns, gated_activation(gate, up, ACTIVATION))
        row += tl.num_programs(1)


@triton.jit
# Triton infers pointer types.
def _quantize_valid_rows(
    activation,  # noqa: ANN001
    counts,  # noqa: ANN001
    output,  # noqa: ANN001
    scales,  # noqa: ANN001
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    valid_rows = tl.load(counts + expert)
    groups_per_row: tl.constexpr = WIDTH // GROUP_SIZE
    columns = tl.arange(0, WIDTH)
    groups = tl.arange(0, groups_per_row)
    while row < valid_rows:
        row_offset = expert.to(tl.int64) * CAPACITY + row.to(tl.int64)
        # Loading the BF16 store here is intentional. Quantizing an unrounded
        # fused FP32 activation would change the approved native FP8 pipeline.
        values = tl.load(activation + row_offset * WIDTH + columns).to(tl.float32)
        grouped = tl.reshape(values, (groups_per_row, GROUP_SIZE))
        absmax = tl.maximum(tl.max(tl.abs(grouped), axis=1), 1e-10)
        # The native CUDA implementation uses division for BOTH operations.
        # Do not substitute the Triton fallback's reciprocal multiplication.
        scale = tl.div_rn(absmax, 448.0)
        normalized = tl.div_rn(grouped, scale[:, None])
        quantized = tl.minimum(tl.maximum(normalized, -448.0), 448.0)
        quantized = tl.reshape(quantized, (WIDTH,)).to(output.dtype.element_ty)
        tl.store(output + row_offset * WIDTH + columns, quantized)
        tl.store(scales + row_offset * groups_per_row + groups, scale)
        row += tl.num_programs(1)


def _require_device_counts(counts: torch.Tensor, source: torch.Tensor) -> None:
    """Check host-visible metadata only; values belong to the native producer."""
    if not source.is_cuda or not counts.is_cuda:
        raise ValueError("valid-token expert buffers and counts require CUDA")
    if counts.dtype is not torch.int32 or counts.ndim != 1:
        raise ValueError("native expert counts must be a one-dimensional int32 tensor")
    if counts.device != source.device or counts.shape[0] != source.shape[0]:
        raise ValueError("native expert counts must match the input device and expert dimension")
    if not counts.is_contiguous():
        raise ValueError("native expert int32 counts must be contiguous")


def activate_valid_expert_tokens(
    gate_up: torch.Tensor, counts: torch.Tensor, *, out: torch.Tensor, activation: GatedActivation = "swiglu"
) -> None:
    """Store the gated product in BF16, leaving unused rows untouched.

    Inputs/outputs must be disjoint contiguous buffers. Native counts satisfy
    0 <= count[e] <= capacity and remain ordered on the caller's CUDA stream.
    Zero valid rows are supported; literal-zero-capacity FP8 is not admitted.
    """
    _require_gated_activation(activation)
    if gate_up.ndim != 3 or gate_up.shape[-1] != _GATE_UP_SIZE:
        raise ValueError("valid-token activation requires [experts, capacity, 1024] gate/up input")
    _require_device_counts(counts, gate_up)
    expected = (gate_up.shape[0], gate_up.shape[1], INTERMEDIATE_SIZE)
    if out.shape != expected or not out.is_cuda or out.device != gate_up.device:
        raise ValueError("valid-token activation output must match input CUDA device and [experts, capacity, 512]")
    if gate_up.dtype is not torch.bfloat16 or out.dtype is not torch.bfloat16:
        raise ValueError("valid-token activation requires BF16 input and output")
    if gate_up.shape[0] <= 0 or gate_up.shape[1] <= 0:
        raise ValueError("valid-token activation requires positive expert count and capacity")
    if not gate_up.is_contiguous() or not out.is_contiguous():
        raise ValueError("valid-token activation buffers must be contiguous")
    _activate_valid_rows[(gate_up.shape[0], 4)](
        gate_up,
        counts,
        out,
        gate_up.shape[1],
        INTERMEDIATE_SIZE,
        activation,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )


def quantize_valid_expert_tokens(
    activation: torch.Tensor,
    counts: torch.Tensor,
    *,
    out: torch.Tensor,
    out_scales: torch.Tensor,
) -> None:
    """Quantize only valid BF16 prefixes to default E4M3 with native FP32 scales.

    Scale layout is contiguous [experts, capacity, 4] for 512-wide rows and
    group size 128. Unused output/scale rows are deliberately not initialized.
    The native GEMMs consume only rows selected by the same device counts.
    """
    if activation.ndim != 3 or activation.shape[-1] != INTERMEDIATE_SIZE:
        raise ValueError("valid-token quantization requires [experts, capacity, 512] activation")
    _require_device_counts(counts, activation)
    if activation.dtype is not torch.bfloat16:
        raise ValueError("valid-token quantization requires the BF16 activation store")
    if out.shape != activation.shape or out.dtype is not torch.float8_e4m3fn:
        raise ValueError("valid-token quantization requires matching default E4M3 output")
    expected_scales = (activation.shape[0], activation.shape[1], _SCALE_GROUPS)
    if out_scales.shape != expected_scales or out_scales.dtype is not torch.float32:
        raise ValueError("native group128 scales must be FP32 [experts, capacity, 4]")
    if out.device != activation.device or out_scales.device != activation.device:
        raise ValueError("valid-token quantization buffers must share one CUDA device")
    if activation.shape[0] <= 0 or activation.shape[1] <= 0:
        raise ValueError("valid-token quantization requires positive expert count and capacity")
    if not activation.is_contiguous() or not out.is_contiguous() or not out_scales.is_contiguous():
        raise ValueError("valid-token quantization buffers and row-major scales must be contiguous")
    _quantize_valid_rows[(activation.shape[0], 4)](
        activation,
        counts,
        out,
        out_scales,
        activation.shape[1],
        INTERMEDIATE_SIZE,
        FP8_BLOCK_SIZE,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )


def _require_native_profile(
    config: FusedMoEConfig,
    quant: FusedMoEQuantConfig,
    max_num_tokens: int,
    num_dispatchers: int,
) -> None:
    if num_dispatchers not in _EP_SIZES or max_num_tokens <= 0:
        raise ValueError("valid-token native experts require EP2/EP8 and positive capacity")
    if (
        config.num_experts != NUM_EXPERTS
        or config.num_local_experts != NUM_EXPERTS // num_dispatchers
        or config.hidden_dim != HIDDEN_SIZE
        or config.intermediate_size_per_partition != INTERMEDIATE_SIZE
        or config.experts_per_token != TOP_K
        or config.in_dtype is not torch.bfloat16
    ):
        raise ValueError("valid-token native experts require the qualified 256-expert BF16 E256/H2048/F512 geometry")
    if config.activation is not MoEActivation.SILU:
        raise ValueError("valid-token native experts require vLLM's SILU split gate/up layout")
    if config.has_bias or config.is_lora_enabled:
        raise ValueError("valid-token native experts do not support bias or LoRA")
    if quant.gemm1_clamp_limit is not None or config.swiglu_limit is not None:
        raise ValueError("valid-token native experts do not support an activation clamp")
    if quant.gemm1_alpha not in (None, 1.0) or quant.gemm1_beta not in (None, 0.0):
        raise ValueError("valid-token native experts do not support extra activation transforms")
    if (
        quant.w1_bias is not None
        or quant.w2_bias is not None
        or quant.w1_zp is not None
        or quant.w2_zp is not None
        or quant.g1_alphas is not None
        or quant.g2_alphas is not None
        or quant.a1_gscale is not None
        or quant.a2_gscale is not None
        or quant.ocp_mx_scheme is not None
    ):
        raise ValueError("valid-token native experts do not support extra bias, zero-point or quantization transforms")
    if quant.quant_dtype is None:
        if quant.weight_quant_dtype is not None or quant.block_shape is not None:
            raise ValueError("valid-token BF16 experts require unquantized native weights and activations")
    elif (
        quant.quant_dtype is not torch.float8_e4m3fn
        or quant.weight_quant_dtype is not torch.float8_e4m3fn
        or quant.block_shape != [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]
        or quant.per_act_token_quant
        or quant.per_out_ch_quant
        or quant.a1_scale is not None
        or quant.a2_scale is not None
        or not isinstance(quant.w1_scale, torch.Tensor)
        or not isinstance(quant.w2_scale, torch.Tensor)
    ):
        raise ValueError("valid-token native FP8 requires dynamic default E4M3, 128x128 blocks and native scales")


class NativeEPValidTokenTritonExperts(BatchedTritonExperts):
    """Native expert interface; only intermediate processing is overridden.

    Subclassing preserves the SDK expert-interface contract and supported
    native prepare/finalize ABI. It does not disguise the new implementation:
    callers must report this actual class and explicitly admit it before use.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
        *,
        activation: GatedActivation = "swiglu",
    ) -> None:
        _require_gated_activation(activation)
        _require_native_profile(moe_config, quant_config, max_num_tokens, num_dispatchers)
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        self.gated_activation = activation
        self._quantized = self._scales = None
        if self.quant_dtype is not None:
            shape = (moe_config.num_local_experts, max_num_tokens * num_dispatchers)
            self._quantized = torch.empty(
                (*shape, INTERMEDIATE_SIZE), dtype=torch.float8_e4m3fn, device=moe_config.device
            )
            self._scales = torch.empty((*shape, _SCALE_GROUPS), dtype=torch.float32, device=moe_config.device)

    @classmethod
    def from_native(
        cls, source: BatchedTritonExperts, *, activation: GatedActivation = "swiglu"
    ) -> "NativeEPValidTokenTritonExperts":
        """Build valid-row experts with the native configuration and dispatch capacity."""
        if type(source) is not BatchedTritonExperts:
            raise ValueError("valid-token installation requires an original native BatchedTritonExperts instance")
        if source.max_num_tokens is None or source.num_dispatchers is None:
            raise ValueError("native expert capacity and dispatcher count must already be initialized")
        return cls(
            source.moe_config, source.quant_config, source.max_num_tokens, source.num_dispatchers, activation=activation
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,  # noqa: ARG002 - upstream vLLM keyword
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,  # noqa: ARG002 - upstream vLLM keyword
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Run native GEMMs with activation and optional FP8 quantization limited to received rows."""
        if activation is not MoEActivation.SILU or apply_router_weight_on_input:
            raise ValueError("valid-token native experts require split gate/up and combine-time routing weights")
        if global_num_experts != NUM_EXPERTS or expert_tokens_meta is None:
            raise ValueError("valid-token native experts require native 256-expert receive metadata")
        if a2_scale is not None:
            raise ValueError("valid-token native FP8 supports only dynamic A2 scales")
        if hidden_states.ndim != 3 or not hidden_states.is_contiguous():
            raise ValueError("native packed expert input must be contiguous [experts, capacity, hidden]")
        expected_dtype = torch.float8_e4m3fn if self.quant_dtype is not None else torch.bfloat16
        if (
            hidden_states.dtype is not expected_dtype
            or w1.dtype is not expected_dtype
            or w2.dtype is not expected_dtype
        ):
            raise ValueError("native expert inputs and loaded weights must retain the qualified BF16/FP8 dtype")
        counts = expert_tokens_meta.expert_num_tokens
        _require_device_counts(counts, hidden_states)
        experts, capacity, n, k, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if (experts, n, k, top_k) != (self.moe_config.num_local_experts, _GATE_UP_SIZE, HIDDEN_SIZE, TOP_K):
            raise ValueError("native expert tensors must retain the qualified E256/H2048/F512 geometry")
        if w2.shape != (experts, HIDDEN_SIZE, INTERMEDIATE_SIZE) or w1.stride(-1) != 1 or w2.stride(-1) != 1:
            raise ValueError("native loaded weight shape/strides changed")
        if output.shape != (experts, capacity, HIDDEN_SIZE) or output.dtype is not torch.bfloat16:
            raise ValueError("native expert output must retain its BF16 packed shape")

        config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k,
            self.quant_config.config_name(hidden_states.dtype),
            capacity,
            block_shape=self.block_shape,
        )
        intermediate1 = _resize_cache(workspace13, (experts, capacity, n))
        intermediate2 = _resize_cache(workspace2, (experts, capacity, INTERMEDIATE_SIZE))
        a1q_scale = normalize_batched_scales_shape(a1q_scale, experts)
        # Native GEMMs already read the device counts and skip invalid rows.
        # Their implementation/configuration and loaded tensor objects stay intact.
        invoke_moe_batched_triton_kernel(
            A=hidden_states,
            B=w1,
            C=intermediate1,
            expert_num_tokens=counts,
            compute_type=tl.bfloat16,
            A_scale=a1q_scale,
            B_scale=self.w1_scale,
            B_zp=self.w1_zp,
            use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
            use_int8_w8a16=self.quant_config.use_int8_w8a16,
            use_int4_w4a16=self.quant_config.use_int4_w4a16,
            config=config,
            per_act_token_quant=self.per_act_token_quant,
            block_shape=self.block_shape,
        )
        activate_valid_expert_tokens(intermediate1, counts, out=intermediate2, activation=self.gated_activation)
        if self.quant_dtype is None:
            intermediate_quantized, a2q_scale = intermediate2, None
        else:
            assert self._quantized is not None
            assert self._scales is not None
            if capacity != self._quantized.shape[1]:
                raise ValueError("native receive capacity changed after pre-capture allocation")
            intermediate_quantized, a2q_scale = self._quantized, self._scales
            quantize_valid_expert_tokens(intermediate2, counts, out=intermediate_quantized, out_scales=a2q_scale)
        invoke_moe_batched_triton_kernel(
            A=intermediate_quantized,
            B=w2,
            C=output,
            expert_num_tokens=counts,
            compute_type=tl.bfloat16,
            A_scale=a2q_scale,
            B_scale=self.w2_scale,
            B_zp=self.w2_zp,
            use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
            use_int8_w8a16=self.quant_config.use_int8_w8a16,
            use_int4_w4a16=self.quant_config.use_int4_w4a16,
            config=config,
            per_act_token_quant=self.per_act_token_quant,
            block_shape=self.block_shape,
        )
