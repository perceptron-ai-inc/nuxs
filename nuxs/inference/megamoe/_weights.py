"""Block-FP8 quantization for natural MegaMoE expert banks."""

import torch


def quantize_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Natural E4M3 with physical FP32 block-(128,128) scales, floor 1e-4."""
    if weight.ndim != 3 or weight.shape[1] % 128 or weight.shape[2] % 128 or not weight.is_floating_point():
        raise ValueError("weights must be floating [E,N,K] with N and K divisible by 128")
    e, n, k = weight.shape
    blocks = weight.float().reshape(e, n // 128, 128, k // 128, 128)
    scale = blocks.abs().amax(dim=(2, 4)).clamp_min(1e-4) / 448.0
    quantized = (blocks / scale[:, :, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized.reshape(e, n, k).contiguous(), scale.contiguous()
