"""Benchmark the preallocated BF16 gated shared combine, not the whole MoE layer."""

from dataclasses import dataclass

import torch

from nuxs.contract import UnsupportedProfileError


@dataclass(frozen=True)
class CombineProfile:
    """Geometry of the gated shared combine microbenchmark."""

    D: int
    T: int
    seed: int = 42


class Combine:
    """Exercise gated shared combine on Hopper with the selected operation."""

    def __init__(self, profile, device, *, fused):
        self.device = torch.device(device)
        if self.device.type != "cuda" or torch.cuda.get_device_capability(self.device) != (9, 0):
            raise UnsupportedProfileError("The gated-combine preset requires an SM90 CUDA device")
        p = CombineProfile(**profile)
        shape = (p.T, p.D)
        if p.T < 1 or p.D < 1 or 8 * p.T * p.D > 64 * 2**20:
            raise ValueError("The gated-combine fixture must fit its 64 MiB per-arm budget")
        rng = torch.Generator(device=self.device).manual_seed(p.seed)
        options = {"device": self.device, "dtype": torch.bfloat16, "generator": rng}
        self.routed = torch.randn(shape, **options)
        self.shared = torch.randn(shape, **options)
        self.gate = torch.randn((shape[0], 1), **options).float().sigmoid().to(torch.bfloat16)
        self.output = torch.empty_like(self.routed)
        self.fused = fused
        if fused:
            # The staged CUDA control and CPU preset listing don't need Triton.
            from nuxs.inference.local.kernels import local_gated_shared_combine

            self.kernel = local_gated_shared_combine
        else:
            self.gated = torch.empty_like(self.routed)

    def run(self):
        if self.fused:
            self.kernel(self.routed, self.shared, self.gate, output=self.output)
        else:
            torch.mul(self.shared, self.gate, out=self.gated)
            torch.add(self.routed, self.gated, out=self.output)
        return {"exact:output": self.output}

    def execution_receipt(self):
        return {
            "native": True,
            "backend": "triton_fused_shared_combine" if self.fused else "aten_cuda_bf16_mul_then_add",
            "output_contract": "gated BF16 multiply rounded before BF16 add; output preallocated",
            "explicit_output_workspace_bytes": self.output.nbytes + (0 if self.fused else self.gated.nbytes),
        }


def staged(profile, device):
    return Combine(profile, device, fused=False)


def fused(profile, device):
    return Combine(profile, device, fused=True)
