"""Real tensor layer arms. No optional backend silently becomes reference math."""

from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path

import torch
from bench_paired import native_manifest

from nuxs import (
    BackendUnavailableError,
    NullExpertConfig,
    SharedExpert,
    auxiliary_losses_from_statistics,
)
from nuxs.inference.local import prepare_local
from nuxs.training import MoE
from nuxs.weights import FP8_BLOCK_SIZE

BALANCE_WEIGHT = 0.03
Z_LOSS_WEIGHT = 0.02


class RoutePattern(StrEnum):
    """Select the number of real routes per token; mixed cycles through 0, 1, min(2, K), K."""

    ALL_REAL = "all_real"
    HALF_REAL = "half_real"
    SINGLETON = "singleton"
    ALL_NULL = "all_null"
    MIXED = "mixed"
    HALF_EMPTY_HALF_FULL = "half_empty_half_full"


class ExpertPlacement(StrEnum):
    """Use the same real experts for each token, or rotate them across tokens."""

    HOT = "hot"
    SPREAD = "spread"


@dataclass(frozen=True)
class LayerProfile:
    """Describe the geometry and options shared by both benchmark arms."""

    D: int = 64
    F: int = 32
    E: int = 4
    M: int = 4
    K: int = 2
    T: int = 16
    route: RoutePattern = RoutePattern.MIXED
    seed: int = 42
    weight_seed: int = 42
    training: bool = False
    task_only: bool = False
    shared: bool = True
    fp8: bool = False
    max_resident_bytes: int = 4 * 2**30
    expert_placement: ExpertPlacement = ExpertPlacement.HOT

    def validate(self):
        if min(self.D, self.F, self.E, self.M, self.K, self.T) <= 0 or self.K > self.E or self.K > self.M:
            raise ValueError("Fixture requires positive dimensions and K<=E,M for every requested route")
        if self.D < self.E + 1:
            raise ValueError("Control-channel fixture needs D>=E+1")
        if self.fp8 and (self.D % FP8_BLOCK_SIZE or self.F % FP8_BLOCK_SIZE):
            raise ValueError("Synthetic block128 weights require exact aligned geometry")
        RoutePattern(self.route)
        ExpertPlacement(self.expert_placement)
        if self.resident_bytes > self.max_resident_bytes:
            raise ValueError("Synthetic paired fixture exceeds explicit allocation budget")

    @property
    def resident_bytes(self) -> int:
        # Conservative paired allocation bound, not an allocator-fit guarantee.
        return 8 * (
            3 * self.E * self.F * self.D
            + (self.E + 1) * self.D
            + 3 * self.F * self.D
            + self.T * (self.D + 3 * self.F + self.K)
        )


def survivor_counts(profile, device):
    t = torch.arange(profile.T, device=device)
    K = profile.K
    if profile.route == RoutePattern.ALL_REAL:
        return torch.full_like(t, K)
    if profile.route == RoutePattern.ALL_NULL:
        return torch.zeros_like(t)
    if profile.route == RoutePattern.SINGLETON:
        return torch.ones_like(t)
    if profile.route == RoutePattern.HALF_REAL:
        return torch.full_like(t, K // 2)
    if profile.route == RoutePattern.HALF_EMPTY_HALF_FULL:
        return (t % 2) * K
    counts = torch.tensor([0, 1, min(2, K), K], device=device)
    return counts[t % 4]


def block_quantize(weight, *, reconstruct):
    """Use the same blocks for native FP8 bytes and the BF16 reference reconstruction."""
    experts, out_features, in_features = weight.shape
    size = FP8_BLOCK_SIZE
    limit = torch.finfo(torch.float8_e4m3fn).max
    blocks = weight.float().reshape(experts, out_features // size, size, in_features // size, size)
    blocks = blocks.permute(0, 1, 3, 2, 4)
    scales = blocks.abs().amax(dim=(-2, -1)).clamp_min(1e-10) / limit
    scales = 2 ** torch.ceil(torch.log2(scales))
    quantized = (blocks / scales[..., None, None]).clamp(-limit, limit).to(torch.float8_e4m3fn)
    if reconstruct:
        quantized = (quantized.float() * scales[..., None, None]).to(torch.bfloat16)
    return quantized.permute(0, 1, 3, 2, 4).reshape_as(weight).contiguous(), scales.contiguous()


class LayerArm:
    """Run one backend arm of the synthetic layer benchmark."""

    def __init__(self, profile, backend, device):
        self.profile = LayerProfile(**profile) if isinstance(profile, dict) else profile
        p = self.profile
        p.validate()
        self.backend, self.device = backend, torch.device(device)
        if backend != "torch-reference" and self.device.type != "cuda":
            raise BackendUnavailableError("Native layer arms require CUDA; reference is explicit only")
        generator = torch.Generator(device=self.device).manual_seed(p.weight_seed)

        def randn(shape):
            return (torch.randn(shape, generator=generator, device=self.device) * 0.02).to(torch.bfloat16)

        up, down = randn((p.E, 2 * p.F, p.D)), randn((p.E, p.D, p.F))
        router = torch.zeros((p.E + 1, p.D), device=self.device, dtype=torch.bfloat16)
        router[:, : p.E + 1] = torch.eye(p.E + 1, device=self.device, dtype=torch.bfloat16)
        shared = SharedExpert(randn((2 * p.F, p.D)), randn((p.D, p.F))) if p.shared else None
        shared_gate = (
            torch.nn.Linear(p.D, 1, bias=False, device=self.device, dtype=torch.bfloat16) if p.shared else None
        )
        if shared_gate is not None:
            with torch.no_grad():
                shared_gate.weight.copy_(randn((1, p.D)))
        config = NullExpertConfig(p.E, p.M, p.K, shared_expert_mode="sigmoid_gated_additive" if p.shared else "absent")
        self.config = config
        generator.manual_seed(p.seed)
        x = randn((p.T, p.D))
        counts = survivor_counts(p, self.device)
        # Strict margins give selected-real counts without unstable random ties.
        ranks = torch.arange(p.E, device=self.device)[None, :]
        if p.expert_placement == ExpertPlacement.SPREAD:
            ranks = (ranks - torch.arange(p.T, device=self.device)[:, None] * max(1, p.K - 1)) % p.E
        x[:, : p.E] = torch.where(
            ranks < counts[:, None], 2 + (p.E - ranks).float() / (p.E + 1), -2 - ranks.float() / (p.E + 1)
        ).to(x.dtype)
        x[:, p.E] = 0
        self.x = x.detach().requires_grad_(p.training)
        self.target = randn((p.T, p.D)).float()
        self.local = None
        self.shared, self.shared_gate = shared, shared_gate
        self.router = router
        self.up_scales = self.down_scales = None
        if p.fp8:
            if p.training:
                raise ValueError("This synthetic FP8 arm is inference-only")
            if backend == "fused":
                raise ValueError("Fused training arm is BF16 only")
            reconstruct = backend == "torch-reference"
            up, self.up_scales = block_quantize(up, reconstruct=reconstruct)
            down, self.down_scales = block_quantize(down, reconstruct=reconstruct)
        if backend in {"torch-reference", "fused"}:
            self.model = MoE(
                config,
                up,
                down,
                router,
                backend="reference" if backend == "torch-reference" else "fused",
                shared_expert=shared,
                shared_gate=shared_gate,
            )
        elif backend in {"local-bf16", "local-fp8"}:
            if p.training or p.fp8 != (backend == "local-fp8"):
                raise ValueError("Local backend precision/mode mismatch")
            self.local = prepare_local(
                config,
                up,
                down,
                num_tokens=p.T,
                up_scales=self.up_scales,
                down_scales=self.down_scales,
            )
            self.model = None
        else:
            raise ValueError("Unknown real backend; use an explicit module:factory for distributed setups")

    def execution_receipt(self):
        implementation = self.local if self.local is not None else self.model
        result = {
            "backend": self.backend,
            "route": self.profile.route,
            "native": self.backend != "torch-reference",
            "implementation": type(implementation).__module__ + "." + type(implementation).__qualname__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        if self.local is not None:
            result["dispatch"] = dict(self.local.receipt)
        elif self.backend == "fused":
            # Only the fused training environment needs the patched QuACK build.
            from nuxs_kernels import quack

            result["quack_gather_abi"] = quack.NULL_EXPERT_GATHER_ABI
            result["quack_manifest_sha256"], _ = native_manifest(Path(quack.__file__).resolve().parent)
            result["dependencies"] = {name: version(name) for name in ("nuxs-kernels", "triton", "nvidia-cutlass-dsl")}
        return result

    def execute(self):
        """Run the layer and any training step, without copying observations."""
        p = self.profile
        if self.local is not None:
            with torch.no_grad():
                logits = torch.nn.functional.linear(self.x, self.router)
                shared = self.shared(self.x) if self.shared else None
                gate = torch.sigmoid(self.shared_gate(self.x).float()).to(self.x.dtype) if self.shared_gate else None
                output = self.local(self.x, logits, shared_output=shared, shared_gate=gate)
            return output, None
        self.model.zero_grad(set_to_none=True)
        self.x.grad = None
        with torch.set_grad_enabled(p.training):
            auxiliary = None
            result = self.model(self.x, collect_router_statistics=p.training and not p.task_only)
            if p.training:
                loss = (result.output.float() * self.target).mean()
                if not p.task_only:
                    auxiliary = auxiliary_losses_from_statistics(result.router_statistics)
                    balance, z = auxiliary
                    loss = loss + BALANCE_WEIGHT * balance + Z_LOSS_WEIGHT * z
                loss.backward()
        return result.output, auxiliary

    def run(self):
        return self.snapshot(*self.execute())

    def snapshot(self, output, auxiliary):
        """Read the completed eager or replayed step without launching a new one."""
        observation = {"output": output.detach().clone()}
        if auxiliary is not None:
            balance, z = auxiliary
            observation["load_balancing_loss"] = balance.detach().clone()
            observation["z_loss"] = z.detach().clone()
        if self.profile.training:
            if self.x.grad is None:
                raise AssertionError("Missing input gradient")
            observation["gradient:input"] = self.x.grad.detach().clone()
            for name, parameter in self.model.named_parameters():
                if parameter.grad is None:
                    raise AssertionError(f"Missing parameter gradient: {name}")
                observation["gradient:" + name] = parameter.grad.detach().clone()
        return observation


def torch_reference(profile, device):
    return LayerArm(profile, "torch-reference", device)


def fused_all_real(profile, device):
    return LayerArm(profile | {"route": RoutePattern.ALL_REAL}, "fused", device)


def fused(profile, device):
    return LayerArm(profile, "fused", device)


def local_bf16(profile, device):
    return LayerArm(profile, "local-bf16", device)


def local_fp8(profile, device):
    return LayerArm(profile, "local-fp8", device)
