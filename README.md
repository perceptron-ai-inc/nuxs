# NuXS: Efficient Execution of Adaptive-Compute MoEs

[![Paper](https://img.shields.io/badge/Paper-PDF-dd9741)](https://papers.perceptron.inc/nuxs_adaptive.pdf)
[![PyPI](https://img.shields.io/pypi/v/nuxs)](https://pypi.org/project/nuxs/)
[![CPU tests](https://img.shields.io/badge/CI-CPU%20tests-675f5c)](https://github.com/perceptron-ai-inc/nuxs/actions/workflows/cpu.yml)

[Blog](https://www.perceptron.inc/blog/nuxs) · [Installation](#installation) · [Training](docs/training.md) · [Inference](docs/inference.md) · [Benchmarks](docs/benchmarks.md)

NuXS lets a pretrained mixture-of-experts (MoE) model choose how many experts to run for each token.
A conventional top-8 router always picks eight. With NuXS, it can pick anywhere from zero to eight.

```text
           Top-8 selections                      Expert evaluations
Token A    [E0] [E1] [E2] [E3] [E4] [E5] [E6] [E7]        8
Token B    [E0] [E1] [E2] [E3] [E4] [ ·] [ ·] [ ·]        5
Token C    [E0] [E1] [ ·] [ ·] [ ·] [ ·] [ ·] [ ·]        2
Token D    [ ·] [ ·] [ ·] [ ·] [ ·] [ ·] [ ·] [ ·]        0
```

Each `·` is a null expert. It takes a slot but contributes zero. NuXS drops null routes before
expert computation and communication. An optional shared expert still runs for every token.

[AdaMoE](https://arxiv.org/abs/2406.13233) and [LongCat-Flash](https://arxiv.org/abs/2509.01322)
also vary the number of experts per token. We use one router row for all null slots, as in
[Kilian et al](https://arxiv.org/abs/2601.15370) and have since leveraged this approach for
[Isaac 0.5](https://www.perceptron.inc/blog/introducing-isaac-0-5).

## Installation

For **GPU training and inference**, install from [PyPI](https://pypi.org/project/nuxs/) in a fresh CPython 3.12 environment:

```sh
pip install 'nuxs[all]'
```

You’ll need an NVIDIA Hopper GPU (SM90), Linux x86-64 with glibc 2.34+, a CUDA 13-compatible driver
and a C compiler. The GPU kernels are included.

For **CPU routing and reference layers**, use Python 3.12 or 3.13:

```sh
pip install nuxs
```

## Start from a pretrained layer

For a SwiGLU layer with a softmax router, pass contiguous BF16 tensors on one [Hopper GPU](#installation):
`up[E,2F,D]` (gate then value), `down[E,D,F]`, `router_weight[E,D]` and `x[tokens,D]`.

```python
from nuxs.training import MoE

layer = MoE.from_pretrained(up, down, router_weight, top_k=8, num_null_slots=8)
output = layer(x).output
```

NuXS reuses the expert weights. The new router row starts at the mean of the original rows unless
you [fit it to a target budget](docs/training.md#converting-a-pretrained-layer). Next token loss gives
this row no gradient, so the [training example](docs/training.md) uses an auxiliary loss.

## Layer time on one H100

Half the routes were null in the paper's FP8 serving experiment. All three implementations used
the same weights, inputs and routing decisions ([Table F3](https://papers.perceptron.inc/nuxs_adaptive.pdf#page=36)).

| FP8 implementation | Time at 16,384 tokens |
|---|---:|
| Zero-weight expert for null routes | 3.32 ms |
| One null score per token, no copies, masked null IDs | 2.44 ms |
| NuXS | 1.52 ms |

In a [separate BF16 training benchmark](docs/benchmarks.md#reproduce-the-h100-results), cutting real
routes from eight to four per token saved 32.1% of the layer's forward and backward time at 16,384 tokens.
Both runs used CUDA graph replay and a shared expert.

## How it works

NuXS implements optimized training kernels so the number of real routes can change
between CUDA graph replays ([paper, §3.2](https://papers.perceptron.inc/nuxs_adaptive.pdf#page=5)).

| Stage | What NuXS does |
|---|---|
| Routing | Compares the top real scores with one null score per token. |
| Scheduling | Groups real routes by expert and leaves out nulls. |
| Fused training | Reserves `tokens × top_k` slots but reads only the packed real routes. |
| Backward | Reads score gradients in expert order without a dense intermediate array. |
| Expert parallelism | Sends only real routes between GPUs. MoonEP balances them during training. |

## Try routing on CPU

Change only the null score in the last column to reproduce the four tokens above:

```python
import torch
from nuxs import NullExpertConfig, route_reference

config = NullExpertConfig(num_real_experts=8, num_null_slots=8, top_k=8)
logits = torch.tensor([[8, 7, 6, 5, 4, 3, 2, 1, null] for null in (0.0, 3.5, 6.5, 9.0)])

routes = route_reference(logits, config)
real = routes.expert_ids < config.num_real_experts
print(real.sum(dim=1).tolist())  # [8, 5, 2, 0]
```

From a checkout of this repository, you can also train a tiny language model for two steps on CPU:

```sh
python examples/training_examples.py train --backend reference --demo
```

<details>
<summary>Build from source</summary>

### Native setup on Hopper

In addition to the [GPU requirements](#installation), install Make and [uv](https://docs.astral.sh/uv/).
From the repository root, set up single-GPU training and run a two-step demo:

```sh
make setup-training
.venv-native/bin/python examples/training_examples.py train --backend fused --demo
```

### Distributed training and serving

Run `make setup-all` instead for MoonEP training and [inference](docs/inference.md).
The build also needs a CUDA-compatible C++ compiler and RDMA headers (`libibverbs-dev` on Ubuntu).

</details>

<details>
<summary>Checks and tests</summary>

```sh
make check
uv run --frozen --group cpu pytest -m 'not cuda and not distributed and not performance'
```

On Hopper after [native setup](#native-setup-on-hopper):

```sh
make test
```

</details>

<details>
<summary>Cite NuXS</summary>

```bibtex
@techreport{guevorguian2026nuxs,
  title = {{NuXS}: Efficient Execution of Adaptive-Compute {MoEs}},
  author = {Guevorguian, Philipp and Aghajanyan, Armen and Shrivastava, Akshat},
  institution = {Perceptron},
  year = {2026},
  url = {https://papers.perceptron.inc/nuxs_adaptive.pdf}
}
```

</details>

[CITATION.cff](CITATION.cff) · Original Perceptron code: [BSD-3-Clause](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
