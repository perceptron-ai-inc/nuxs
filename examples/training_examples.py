"""Train a tiny language model or MoE layer, or calibrate a null router row."""

import argparse
import copy
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from nuxs import (
    GATED_ACTIVATIONS,
    MoEOutput,
    NullExpertConfig,
    SharedExpert,
    auxiliary_losses_from_statistics,
    fit_calibrated_null_row,
    mean_null_row,
)
from nuxs.tolerance import compare_bf16
from nuxs.training import MoE, ParallelExperts
from nuxs.training.constants import MOONEP_EP_SIZES, PROJECTION_ALIGNMENT

SEED = 42
TOP_K, NULL_SLOTS = 4, 8
NUM_EXPERTS = 8
CALIBRATION_WIDTH = 4
FIT_ROWS, CHECK_ROWS = 128, 64

# The single-device demo uses the smallest aligned D and F. MoonEP shards only the expert axis.
EP_EXPERTS_PER_RANK = 4
EP_HIDDEN_SIZE, EP_INTERMEDIATE_SIZE = 1024, 256
WEIGHT_STD, EP_INPUT_STD = 0.02, 0.2
NULL_LOGIT_BOOST = 100

VOCAB = 32
MODEL_BATCH_SIZE = 2
MODEL_TOKENS, LAYER_TOKENS, EP_TOKENS = 12, 128, 256
MODEL_STEPS, MODEL_LR = 2, 0.05
LAYER_STEPS, LAYER_LR = 1, 0.01
EP_LAYER_STEPS, EP_LAYER_LR = 3, 0.001
BALANCE_WEIGHT, Z_WEIGHT = 0.03, 0.02


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    examples = parser.add_subparsers(dest="example", required=True)

    train = examples.add_parser("train", help="train a tiny language model or a single layer")
    weights = train.add_mutually_exclusive_group()
    weights.add_argument("--weights", type=Path, help="torch.save file with up, down, and router tensors")
    weights.add_argument("--demo", action="store_true", help="generate synthetic weights (default)")
    train.add_argument("--backend", choices=("reference", "fused", "moonep"), required=True)
    train.add_argument("--activation", choices=GATED_ACTIVATIONS, default="swiglu", help="routed expert activation")
    train.add_argument("--workload", choices=("model", "layer"), default="model")
    train.add_argument(
        "--tokens",
        type=int,
        help=f"tokens per rank (defaults: model={MODEL_TOKENS}, layer={LAYER_TOKENS}, MoonEP={EP_TOKENS})",
    )
    train.add_argument("--compare-reference", action="store_true", help="compare layer outputs and gradients")

    initialize = examples.add_parser("initialize", help="fit and check a null row on synthetic or supplied activations")
    initialize.add_argument("--weights", type=Path, help="real router weight tensor")
    initialize.add_argument("--fit", type=Path, help="activations for fitting")
    initialize.add_argument("--check", type=Path, help="held-out activations")
    initialize.add_argument("--output", type=Path, required=True, help="new row file; also writes <output>.json")
    initialize.add_argument("--target-real-routes", type=int, default=TOP_K // 2)
    initialize.add_argument("--seed", type=int, default=SEED)

    for command in (train, initialize):
        command.add_argument("--null-slots", type=int, default=NULL_SLOTS)
        command.add_argument("--top-k", type=int, default=TOP_K)

    args = parser.parse_args()
    if args.example == "initialize":
        initialize_row(args, initialize)
    else:
        run_training(args, train)


def initialize_row(args, parser):
    supplied = (args.weights, args.fit, args.check)
    if any(value is not None for value in supplied) and not all(value is not None for value in supplied):
        parser.error("--weights, --fit and --check must be supplied together")
    report_path = Path(f"{args.output}.json")
    for path in (args.output, report_path):
        if os.path.lexists(path):
            parser.error(f"refusing to overwrite {path}")
    if args.weights is None:
        generator = torch.Generator().manual_seed(args.seed)
        weights = torch.randn(NUM_EXPERTS, CALIBRATION_WIDTH, generator=generator)
        # Reserve the last rows for measuring routing after calibration, never for fitting.
        population = torch.randn(FIT_ROWS + CHECK_ROWS, CALIBRATION_WIDTH, generator=generator)
        fit, check = population.split((FIT_ROWS, CHECK_ROWS))
        provenance = {
            "input": "synthetic",
            "seed": args.seed,
            "fit_rows": [0, FIT_ROWS],
            "check_rows": [FIT_ROWS, len(population)],
        }
    else:
        weights, fit, check = (torch.load(path, map_location="cpu", weights_only=True) for path in supplied)
        if not all(isinstance(tensor, torch.Tensor) for tensor in (weights, fit, check)):
            parser.error("each input file must contain one tensor, not a checkpoint/schema")
        provenance = {"input": "supplied tensors", "disjointness": "caller must ensure fit/check rows are disjoint"}
    config = NullExpertConfig(weights.shape[0], args.null_slots, args.top_k)
    result = fit_calibrated_null_row(weights, fit, config, args.target_real_routes, check_activations=check)
    report = json.dumps({"provenance": provenance, **result.report}, indent=2)
    # Exclusive opens cover races after the preflight check. Only roll back files we created.
    with ExitStack() as rollback:
        with args.output.open("xb") as row:
            rollback.callback(args.output.unlink, missing_ok=True)
            torch.save(result.null_row, row)
        with report_path.open("x", encoding="utf-8") as sidecar:
            rollback.callback(report_path.unlink, missing_ok=True)
            sidecar.write(report + "\n")
        rollback.pop_all()
    print(report)


class Model(nn.Module):
    """Train a small language model around the selected MoE backend."""

    def __init__(self, moe):
        super().__init__()
        d = moe.up.shape[-1]
        options = {"device": moe.up.device, "dtype": moe.up.dtype}
        self.embedding = nn.Embedding(VOCAB, d, **options)
        self.moe = moe
        self.head = nn.Linear(d, VOCAB, bias=False, **options)

    def forward(self, token_ids):
        hidden = self.embedding(token_ids)
        # Route one row per token, then restore the batch and sequence axes for the residual.
        result = self.moe(hidden.flatten(0, 1), collect_router_statistics=True)
        logits = self.head(hidden + result.output.view_as(hidden))
        return logits, result.router_statistics


class EPLayer(nn.Module):
    """Example integration: MoonEP owns routed experts; the application owns the replicas."""

    def __init__(self, experts, router, shared, shared_gate):
        super().__init__()
        self.experts = experts
        self.router = nn.Parameter(router)
        self.shared = shared
        self.shared_gate = shared_gate

    @property
    def up(self):
        return self.experts.up

    def forward(self, x, *, collect_router_statistics=False, force_null=False):
        logits = F.linear(x.float(), self.router)
        if force_null:
            logits = torch.cat((logits[:, :-1] - NULL_LOGIT_BOOST, logits[:, -1:] + NULL_LOGIT_BOOST), dim=1)
        result = self.experts(x, logits, collect_router_statistics=collect_router_statistics)
        if self.shared is not None:
            shared = self.shared(x) * self.shared_gate(x).float().sigmoid().to(x.dtype)
            result = MoEOutput(result.output + shared, result.router_statistics)
        return result


def make_layer(args, *, device, group=None, local_rng=None):
    ep = group is not None
    rank, world = (group.rank(), group.size()) if ep else (0, 1)
    dtype = torch.float32 if args.backend == "reference" else torch.bfloat16
    router_dtype = torch.float32 if ep else dtype
    # Tensor-only weight files carry no shared branch; do not invent random "recovered" shared weights.
    with_shared = args.workload == "layer" and args.weights is None
    if args.weights is None:
        if ep:
            e, d, f = world * EP_EXPERTS_PER_RANK, EP_HIDDEN_SIZE, EP_INTERMEDIATE_SIZE
        else:
            e, d, f = NUM_EXPERTS, PROJECTION_ALIGNMENT, PROJECTION_ALIGNMENT
        bank_options = {"device": device, "dtype": dtype, "generator": local_rng}
        up = torch.randn(e // world, 2 * f, d, **bank_options) * WEIGHT_STD
        down = torch.randn(e // world, d, f, **bank_options) * WEIGHT_STD
        router = torch.randn(e + int(with_shared), d, device=device, dtype=router_dtype) * WEIGHT_STD
    else:
        weights = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=ep)
        up, down, router = (weights[key] for key in ("up", "down", "router"))
        e, d, f = up.shape[0], up.shape[-1], down.shape[-1]
        if e % world or up.shape != (e, 2 * f, d) or down.shape != (e, d, f):
            raise ValueError("Expected up[E,2F,D] and down[E,D,F] with E divisible by the world size")
        start = rank * (e // world)
        owned = slice(start, start + e // world)
        up, down = (bank[owned].to(device=device, dtype=dtype).contiguous() for bank in (up, down))
    if router.shape not in ((e, d), (e + 1, d)):
        raise ValueError("Expected router[E,D] or router[E+1,D]")
    pretrained = router.shape == (e, d)
    if pretrained and ep:
        router = torch.cat((router, mean_null_row(router)))
    router = router.to(device=device, dtype=router_dtype).contiguous()

    shared = gate = None
    if with_shared:
        # The outer sigmoid belongs to MoE (or EPLayer), not to the shared SwiGLU itself.
        shared = SharedExpert(
            nn.Linear(d, 2 * f, bias=False, device=device, dtype=dtype).weight,
            nn.Linear(f, d, bias=False, device=device, dtype=dtype).weight,
        )
        gate = nn.Linear(d, 1, bias=False, device=device, dtype=dtype)
    if ep:
        config = NullExpertConfig(e, args.null_slots, args.top_k, activation=args.activation)
        experts = ParallelExperts(config, up, down, num_tokens=args.tokens, group=group)
        return EPLayer(experts, router, shared, gate), None
    options = {"backend": args.backend, "shared_expert": shared, "shared_gate": gate}
    if pretrained:
        # Appends the mean null row; pass null_row=fit_calibrated_null_row(...).null_row for a calibrated one.
        layer = MoE.from_pretrained(
            up, down, router, top_k=args.top_k, num_null_slots=args.null_slots, activation=args.activation, **options
        )
    else:
        shared_mode = "sigmoid_gated_additive" if with_shared else "absent"
        config = NullExpertConfig(
            e, args.null_slots, args.top_k, shared_expert_mode=shared_mode, activation=args.activation
        )
        layer = MoE(config, up, down, router, **options)
    oracle = None
    if args.compare_reference:
        # The reference backward must not accumulate into the optimizer's parameters.
        oracle = MoE(
            layer.config,
            up.clone(),
            down.clone(),
            layer.router_weight.detach().clone(),
            backend="reference",
            shared_expert=copy.deepcopy(shared),
            shared_gate=copy.deepcopy(gate),
        )
    return layer, oracle


def check_norm(actual, expected, *, gradient=False):
    result = compare_bf16(actual, expected, gradient=gradient)
    if not result.passed:
        raise AssertionError(f"Forward/backward norm gate failed: {result.error_norm} > {result.bound}")


def batch_auxiliary_losses(statistics, group):
    """Weight local probabilities by global route frequencies for equal-size ranks."""
    if group is not None:
        counts = statistics.counts.clone()
        dist.all_reduce(counts, group=group)
        # The loss divides by local tokens, so use the mean count per rank.
        statistics = statistics._replace(counts=counts.div_(group.size()))
    return auxiliary_losses_from_statistics(statistics)


def _layer_objective(args, layer, oracle, diagnostics, *, device, group, rank, local_rng):
    x = torch.empty(args.tokens, layer.up.shape[-1], device=device, dtype=layer.up.dtype)
    if group is None:
        x.normal_()
    x.requires_grad_()
    target = torch.empty_like(x).normal_(generator=local_rng)

    def loss_for(result):
        balance, z = batch_auxiliary_losses(result.router_statistics, group)
        loss = F.mse_loss(result.output.float(), target.float()) + BALANCE_WEIGHT * balance + Z_WEIGHT * z
        return loss, balance, z

    compare = None
    if oracle is not None:
        ref_x = x.detach().clone().requires_grad_()
        expected = oracle(ref_x, collect_router_statistics=True)
        loss_for(expected)[0].backward()

        def compare():
            check_norm(diagnostics["output"], expected.output)
            check_norm(x.grad, ref_x.grad, gradient=True)
            for p, q in zip(layer.parameters(), oracle.parameters(), strict=True):
                check_norm(p.grad, q.grad, gradient=True)

    def objective(step):
        if group is not None:
            # Rank zero participates in every collective even in an all-null source step.
            with torch.no_grad():
                x.normal_(std=EP_INPUT_STD, generator=local_rng)
            x.grad = None
            result = layer(
                x,
                collect_router_statistics=True,
                force_null=(args.weights is None and step == EP_LAYER_STEPS // 2 and rank == 0),
            )
        else:
            result = layer(x, collect_router_statistics=True)
        loss, balance, z = loss_for(result)
        diagnostics.update(load_balancing_loss=balance.detach(), z_loss=z.detach())
        if compare is not None:
            diagnostics["output"] = result.output.detach()
        return loss, result.router_statistics.counts

    return objective, compare


def _finish_ep_gradients(layer, model, group):
    layer.experts.finish()
    # Expert shards are already reduced by MoonEP. Sum only application replicas.
    up, down = layer.experts.up, layer.experts.down
    for parameter in model.parameters():
        if parameter is not up and parameter is not down:
            dist.all_reduce(parameter.grad, group=group)


def run(args, *, device, group=None):
    rank, world = (group.rank(), group.size()) if group is not None else (0, 1)
    # Replicas must start identical. Only expert shards and per-rank data use a private stream.
    torch.manual_seed(SEED)
    local_rng = torch.Generator(device=device).manual_seed(SEED + 1 + rank) if group is not None else None
    layer, oracle = make_layer(args, device=device, group=group, local_rng=local_rng)
    diagnostics = {}
    compare = None
    if args.workload == "model":
        model = Model(layer)
        # One extra token per sequence supplies the shifted targets without changing the routed row count.
        batch_size = MODEL_BATCH_SIZE if args.tokens % MODEL_BATCH_SIZE == 0 else 1
        batch = (torch.arange(args.tokens + batch_size, device=device) + rank).view(batch_size, -1) % VOCAB
        steps, learning_rate = MODEL_STEPS, MODEL_LR

        def objective(_step):
            logits, statistics = model(batch[:, :-1])
            balance, z = batch_auxiliary_losses(statistics, group)
            cross_entropy = F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten())
            loss = cross_entropy + BALANCE_WEIGHT * balance + Z_WEIGHT * z
            return loss, statistics.counts

    else:
        model = layer
        steps, learning_rate = (EP_LAYER_STEPS, EP_LAYER_LR) if group is not None else (LAYER_STEPS, LAYER_LR)
        objective, compare = _layer_objective(
            args, layer, oracle, diagnostics, device=device, group=group, rank=rank, local_rng=local_rng
        )

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss, counts = objective(step)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        # Both MoonEP and the replica all-reduces sum gradients, so normalize exactly once.
        (loss / world).backward()
        if group is not None:
            _finish_ep_gradients(layer, model, group)
        elif compare is not None:
            compare()
        optimizer.step()
        loss = loss.detach()
    del optimizer
    diagnostics.pop("output", None)
    diagnostics["loss"] = loss
    num_real_experts = layer.up.shape[0] * world
    diagnostics["real_experts_per_token"] = counts[:num_real_experts].sum() / args.tokens
    if group is not None:
        metrics = torch.stack(tuple(diagnostics.values()))
        dist.all_reduce(metrics, group=group)
        diagnostics = dict(zip(diagnostics, metrics.div_(world), strict=True))
    report = {
        "backend": args.backend,
        "activation": args.activation,
        "workload": args.workload,
        "tokens": args.tokens,
        "top_k": args.top_k,
        "optimizer_steps": steps,
        **{key: float(value) for key, value in diagnostics.items()},
    }
    if oracle is not None:
        report["reference_comparison"] = "passed"
    if group is not None:
        layer.experts.close()
    if rank == 0:
        print(json.dumps(report), flush=True)


def run_training(args, parser):
    ep = args.backend == "moonep"
    if args.tokens is None:
        args.tokens = EP_TOKENS if ep else (MODEL_TOKENS if args.workload == "model" else LAYER_TOKENS)
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.compare_reference and (ep or args.workload != "layer"):
        parser.error("--compare-reference requires --workload layer with fused or reference")
    if args.backend != "reference" and not torch.cuda.is_available():
        parser.exit(2, f"{args.backend} requires CUDA; use --backend reference explicitly for a CPU demo\n")
    if not ep:
        run(args, device=torch.device("cpu" if args.backend == "reference" else "cuda"))
        return
    if int(os.environ.get("WORLD_SIZE", "1")) not in MOONEP_EP_SIZES or "LOCAL_RANK" not in os.environ:
        sizes = " or ".join(map(str, MOONEP_EP_SIZES))
        parser.error(f"MoonEP requires torchrun with {sizes} ranks on one Hopper NVSwitch host")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    # On collective failure let torchrun abort; do not enter cleanup on only a subset of ranks.
    run(args, device=device, group=dist.group.WORLD)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
