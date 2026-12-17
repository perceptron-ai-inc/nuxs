# Training

This example takes one training step on [Hopper](../README.md#native-setup-on-hopper).
It uses random weights in place of a checkpoint and trains the layer to reconstruct its input.

```python
import torch
from nuxs import auxiliary_losses_from_statistics
from nuxs.training import MoE

E, D, F = 8, 128, 128
opts = {"device": "cuda", "dtype": torch.bfloat16}
up = torch.empty(E, 2 * F, D, **opts).normal_(std=0.02)
down = torch.empty(E, D, F, **opts).normal_(std=0.02)
router = torch.empty(E, D, **opts).normal_(std=0.02)
x = torch.randn(128, D, **opts)

layer = MoE.from_pretrained(up, down, router, top_k=8, num_null_slots=8)
optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
result = layer(x, collect_router_statistics=True)
balance, z = auxiliary_losses_from_statistics(result.router_statistics)
loss = (result.output.float() - x.float()).square().mean() + 0.03 * balance + 0.02 * z
loss.backward()
optimizer.step()
```

The reconstruction loss updates the real experts and router rows. Only the
[balancing and z losses](tensor-contract.md#exact-auxiliary-objectives) give the null row a gradient.
For CPU, set `opts = {"device": "cpu", "dtype": torch.float32}` and pass
`backend="reference"` to `MoE.from_pretrained`.

For expert weights split across GPUs, use [`ParallelExperts`](#parallelexperts).

## Converting a pretrained layer

Use `MoE.from_pretrained` for an **unconverted softmax** layer. It reuses the
expert banks and shared modules, but replaces the real `[E,D]` router with a new
`[E+1,D]` parameter. Without `null_row`, the last row starts at the mean of the real rows.
For a router that already has a null row, use the [regular constructor](#moe).

Start with a tensor-only `banks.pt` containing `up[E,2F,D]`, `down[E,D,F]` and
`router[E,D]`. If gate and value weights are separate `[E,F,D]` tensors, pack them
once with `torch.cat((gate, value), dim=1)`. The packed tensor is the one that trains.

**Optional: target four real experts out of eight.** Collect two disjoint sets of
`[tokens,D]` inputs to this layer. Fit the row on a full-rank sample with at least
`D` tokens, then inspect the held-out route histogram. The target is not a hard cap.

```python
import dataclasses

import torch

from nuxs import NullExpertConfig, auxiliary_losses_from_statistics, fit_calibrated_null_row
from nuxs.training import MoE

weights = torch.load("banks.pt", map_location="cpu", weights_only=True)
fit_x, check_x = (torch.load(path, weights_only=True) for path in ("fit.pt", "check.pt"))
E = weights["router"].shape[0]
M, K, R = 8, 8, 4  # logical null slots, top-k, target real experts
calibration = fit_calibrated_null_row(
    weights["router"], fit_x, NullExpertConfig(E, M, K), target_real_routes=R, check_activations=check_x
)
print(calibration.report["check"])
```

**Convert before building the optimizer.** Move the weights to one GPU with matching
dtypes. This example keeps an existing gated shared branch (`shared` and `gate`).
Omit `shared_gate` for an ungated branch or both arguments for no shared branch.
Optimizer state for the old router no longer matches its shape.

```python
up, down = (weights[key].to("cuda", torch.bfloat16).contiguous() for key in ("up", "down"))
layer = MoE.from_pretrained(
    up,
    down,
    weights["router"].to("cuda", torch.bfloat16),
    top_k=K,
    num_null_slots=M,
    null_row=calibration.null_row,  # omit for the mean row
    shared_expert=shared,
    shared_gate=gate,
)
assert layer.up.data_ptr() == up.data_ptr()
optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-5)

result = layer(x, collect_router_statistics=True)  # x: contiguous BF16 [T,D]
balance, z = auxiliary_losses_from_statistics(result.router_statistics)
loss = loss_fn(result.output) + 0.03 * balance + 0.02 * z
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
real_per_token = result.router_statistics.counts[:E].sum() / x.shape[0]  # compare with R
```

The null row receives no gradient from `loss_fn`. The balancing and z losses can train it;
weight decay and optimizer momentum can also move it. The budget can drift even
with a fixed row as activations and real logits change. Monitor `real_per_token`;
the coefficients above are examples, not tuned values. In a larger model, install
the converted layer before building the optimizer over `model.parameters()`.

**Resume without adding another null row.** Save tensors and plain values, then
rebuild the layer with the saved `[E+1,D]` router. Restore the optimizer last,
with parameters in the original order. The example below uses both `shared` and `gate`.
For each module you omit, also omit its save entry, load call and constructor argument.

```python
torch.save(
    {
        "config": dataclasses.asdict(layer.config),
        "up": layer.up.detach(),
        "down": layer.down.detach(),
        "router": layer.router_weight.detach(),
        "shared": layer.shared_expert.state_dict(),
        "shared_gate": layer.shared_gate.state_dict(),
        "optimizer": optimizer.state_dict(),
    },
    "step.pt",
)

state = torch.load("step.pt", map_location="cuda", weights_only=True)
shared.load_state_dict(state["shared"])
gate.load_state_dict(state["shared_gate"])
layer = MoE(
    NullExpertConfig(**state["config"]),
    state["up"],
    state["down"],
    state["router"],
    shared_expert=shared,
    shared_gate=gate,
)
optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-5)
optimizer.load_state_dict(state["optimizer"])
```

Use the Python example above to resume training. The demo's `--weights step.pt`
loads only `up`, `down` and `router`. It starts a new optimizer and omits the
shared branch. Pass the checkpoint's `--top-k`, `--null-slots` and `--activation`
explicitly. The demo defaults to `swiglu`.

## MoE

If the router already has `E+1` rows, pass it directly to `MoE`:

```python
from nuxs import NullExpertConfig
from nuxs.training import MoE

layer = MoE(NullExpertConfig(E, M, K), up, down, router_weight)
```

`MoE` defaults to the `fused` backend, which uses bundled routing and reduction kernels and QuACK
for expert GEMMs. Pass `backend="reference"` to run the same layer in plain PyTorch, including
on CPU. Native execution never silently falls back. See [tensor contracts](tensor-contract.md)
for logical routes and null-row initialization.

Choose the [routed activation](tensor-contract.md#routed-activations) with `NullExpertConfig(E, M, K, activation="geglu")`
or `MoE.from_pretrained(..., activation="geglu")`. Match the checkpoint's gate; the default is `swiglu`.
Both `MoE` and `ParallelExperts` use the same gate for forward, backward and recomputation.
Try `python examples/training_examples.py train --backend reference --workload layer --activation geglu` on CPU.

Forward never computes a loss. Both layers return `result.output` and skip collecting router statistics by default.
If you need an auxiliary objective, pass `collect_router_statistics=True`, then compute it from
`result.router_statistics` outside `forward`. The standalone `auxiliary_losses_from_statistics` helper implements the
[unweighted balancing and z objectives](tensor-contract.md#exact-auxiliary-objectives).
You supply `loss_fn` and choose the coefficients. If you select your own routes, call
`auxiliary_losses(logits, routes, config)` directly.

For fused training, put these contiguous BF16 tensors on one SM90 GPU:
`x[T,D]`, `up[E,2F,D]` (gate rows first), `down[E,D,F]` and `router_weight[E+1,D]`.
Both `D` and `F` must be multiples of 128. `E` must be a multiple of 8 and at most
4096. Choose `1 <= K <= min(E,128)` and at least one logical null slot.
The fused router uses softmax without bias. Use `backend="reference"` for sigmoid
or an expert selection bias of shape `[E]`.

The layer keeps the `nn.Parameter` objects you pass in. It gives the GEMMs permuted
views of the weights, so optimizer updates take effect without a refresh. Rebuild
the layer if you change dtype or device. Warm up each shape before graph capture.

For `D=2048` and `F=512`, preparation warns but allows `(E,K)` = `(32,10)`,
`(32,16)`, `(64,16)`, `(128,16)` and `(160,16)`. In a historical BF16 sweep,
some [gradients exceeded the comparison tolerance](benchmarks.md#known-limits)
when routes changed between replays. Compare gradients against `backend="reference"`
on your workload.

The fused router selects logical routes and normalizes only the selected real scores before applying `route_scale`. It allocates metadata at fixed T×K capacity, reading only the live prefix. Real IDs are live even at score zero; null storage is not read. For a singleton surviving route the selected task score is constant, so its VJP does not read score-gradient storage. When requested, auxiliary gradients still flow through the same FP32-promoted physical-logit node as task gradients. Empty reductions overwrite empty expert-gradient banks with zero.

By default, `MoE` has no shared expert. To run one on every token, including tokens
with only null routes, choose a shared mode when you construct the layer.
For a learned gate, pass a linear projection that produces one logit per token:

```python
from torch import nn

from nuxs import SharedExpert

shared = SharedExpert(shared_up, shared_down)  # [2F,D] and [D,F]
gate = nn.Linear(up.shape[-1], 1, bias=False, device=up.device, dtype=up.dtype)
config = NullExpertConfig(E, M, K, shared_expert_mode="sigmoid_gated_additive")
layer = MoE(config, up, down, router_weight, shared_expert=shared, shared_gate=gate)
```

`MoE` applies sigmoid in FP32. Leave `SharedExpert.gate` unset so the gate runs once.
For an unconditional sum, set `shared_expert_mode="ungated_additive"` and omit
`shared_gate`. `MoE.from_pretrained` infers the mode from the modules you supply.

[`layer.py`](../nuxs/training/layer.py) owns layer construction, pretrained conversion,
and the shared branch. [`fused.py`](../nuxs/training/fused.py) prepares and runs the native backend.
The private [`_router.py`](../nuxs/training/_router.py) owns fused routing and metadata;
[`_projections.py`](../nuxs/training/_projections.py) owns expert GEMMs and their gradients.

## ParallelExperts

`ParallelExperts` uses MoonEP to send real routes to other GPUs and combine the
outputs. MoonEP sums each expert's weight gradients on the rank that owns it.
You must reduce gradients for the replicated router and any replicated shared
branch separately.

Use an initialized NCCL group of 2 or 8 ranks on one node with NVSwitch multicast.
Select one SM90 GPU per rank before constructing the layer. Every rank must use
the same `NullExpertConfig`, positive token count `T`, bank shapes, `num_sms`
and `token_padding`. In particular, all ranks must agree on `M` because they
sum `E+M` logical counts below.

Both `D` and `F` must be multiples of 128, `K <= 32`, and `E` must divide evenly
across ranks. Pass contiguous BF16 shards `[E/EP,2F,D]` and `[E/EP,D,F]`.
MoonEP does not round expert counts up to meet the GPU's virtual memory alignment
requirements. Create the optimizer after the layer and keep its parameters in place.

This step assumes the same number of tokens per rank and a `loss_fn` that returns
the local mean. Each rank starts with the same trainable FP32 `router` with `E+1`
output rows. If you add a replicated shared branch, include its parameters in
`replicas` and add its output to `result.output` before computing the loss.

```python
import torch
import torch.distributed as dist

from nuxs import auxiliary_losses_from_statistics
from nuxs.training import ParallelExperts

layer = ParallelExperts(config, local_up, local_down, num_tokens=T, group=ep_group)
replicas = list(router.parameters())
optimizer = torch.optim.SGD([*layer.parameters(), *replicas], lr=0.001)

optimizer.zero_grad(set_to_none=True)
result = layer(x, router(x.float()), collect_router_statistics=True)
stats = result.router_statistics
counts = stats.counts.clone()
dist.all_reduce(counts, group=ep_group)
world = ep_group.size()
balance, z = auxiliary_losses_from_statistics(stats._replace(counts=counts.div_(world)))
loss = loss_fn(result.output) + 0.03 * balance + 0.02 * z
(loss / world).backward()
layer.finish()
for parameter in replicas:
    dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=ep_group)
optimizer.step()
```

MoonEP supports first-order eager execution and activation checkpointing. It does
not support CUDA graphs, `torch.compile`, multiple nodes or higher-order derivatives.

`ParallelExperts.forward` selects routes from physical logits with the PyTorch selector.
If you already selected the routes, pass `LogicalRoutes` to `execute(x, routes)`. Use IDs
in `[0,E)` for real experts and `[E,E+M)` for nulls. `execute` does not renormalize scores.
Add any shared branch outside the layer.

The planner counts every real route, even at zero weight. It divides the routes evenly
across ranks and assigns one extra to each of the first ranks until none remain.
Every rank enters the collectives, even if it sends no routes.

**Planner note:** `-1` marks an inactive slot in `ExecutionRoutes`. MoonEP uses a separate
encoding for packed destinations. A duplicate shares the payload for row `r` and still
contributes: its destination is `-r-1`, so `-1` means a duplicate of row 0. Only
`INACTIVE_ROUTE` (the int32 minimum) marks an inactive destination.

The division by `world` gives each rank its share of the global mean. Sum the replica
gradients once. Do not also run DDP's default gradient averaging on these parameters.
MoonEP has already summed the expert gradients on their owners.

Reduce logical route counts **before** multiplying by each rank's mean probabilities.
Averaging the local balancing losses gives a different result when ranks select
different experts. The training runner reports mean losses across ranks and a
per-rank `tokens` count.

The forward pass saves its own copy of the inputs and scores it receives so
MoonEP can reuse the transport buffers. During backward, MoonEP restores the
replica weights for that batch and sends the output gradients to those replicas.
It recomputes the expert derivatives, combines the input and score gradients,
and sums the weight gradients on each expert's owner.

All ranks finish compiling before launching kernels that use barriers.

Call `finish()` after backward and before stepping or loading weights. With multiple layers,
finish in the same order on every rank. Release the graphs and optimizer references,
then call `close()` on all ranks before destroying the group. If a native operation
fails and leaves the layer in an unknown state, abort the run. Retrying on one
rank can strand the others.
