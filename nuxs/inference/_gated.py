"""Compile-time gates shared by the optional Triton inference kernels."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def gated_activation(gate: tl.tensor, up: tl.tensor, ACTIVATION: tl.constexpr) -> tl.tensor:
    """Round the gate and then the product to BF16, exposing FP32 to the quantizer."""
    half = 0.5 * gate
    if ACTIVATION == "swiglu":
        activated = tl.div_rn(gate, 1.0 + tl.exp(-gate))
    elif ACTIVATION == "swiglu-tanh":
        activated = half * libdevice.tanh(half) + half
    elif ACTIVATION == "swiglu_oai":
        activated = gate * tl.sigmoid(1.702 * gate)
        up = up + 1.0
    elif ACTIVATION == "swiglu_oai-tanh":
        activated = half * libdevice.tanh(1.702 * half) + half
        up = up + 1.0
    elif ACTIVATION == "reglu":
        activated = tl.where(gate <= 0.0, 0.0, gate)
    elif ACTIVATION == "geglu":
        z = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
        activated = half * (1.0 + libdevice.tanh(z))
    else:
        tl.static_assert(ACTIVATION == "glu", "unsupported gated activation")
        activated = tl.sigmoid(gate)
    rounded = activated.to(tl.bfloat16).to(tl.float32)
    return (rounded * up).to(tl.bfloat16).to(tl.float32)
