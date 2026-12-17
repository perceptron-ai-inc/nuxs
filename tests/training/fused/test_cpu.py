import copy
import dataclasses
import warnings

import pytest
import torch
from torch import nn

from nuxs.contract import (
    BackendUnavailableError,
    LogicalRoutes,
    NullExpertConfig,
    UnsupportedProfileError,
)
from nuxs.initialization import mean_null_row
from nuxs.reference import SharedExpert, gated_experts, route_reference
from nuxs.routing import LiveRouteMetadata
from nuxs.routing.auxiliary import auxiliary_losses, auxiliary_losses_from_statistics
from nuxs.training import MoE
from nuxs.training.fused import FusedBackend, prepare_fused_backend


def banks(e=8, d=128, f=128, dtype=torch.float32):
    gen = torch.Generator().manual_seed(42)
    return (
        torch.randn(e, 2 * f, d, generator=gen, dtype=dtype) * 0.02,
        torch.randn(e, d, f, generator=gen, dtype=dtype) * 0.02,
        torch.randn(e + 1, d, generator=gen, dtype=dtype) * 0.02,
    )


def test_cpu_never_silently_selects_reference():
    up, down, _ = banks(dtype=torch.bfloat16)
    with pytest.raises(BackendUnavailableError):
        prepare_fused_backend(up, down)


def test_zero_token_projection_keeps_every_differentiable_input_connected():
    # The empty branch returns before native execution, so no native module is required.
    x = torch.empty(0, 128, dtype=torch.bfloat16, requires_grad=True)
    up = torch.empty(8, 256, 128, dtype=x.dtype, requires_grad=True)
    down = torch.empty(8, 128, 128, dtype=x.dtype, requires_grad=True)
    scores = torch.empty(0, dtype=torch.float32, requires_grad=True)
    routes = torch.empty(0, dtype=torch.int32)
    backend = FusedBackend(x.device, x.dtype, (8, 128, 128))
    offsets, token_offsets = torch.zeros(9, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
    metadata = LiveRouteMetadata(scores, offsets, routes, routes, routes, token_offsets)
    output = backend._project(x, up, down, metadata, 4)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    gradients = torch.autograd.grad(output.sum(), (x, up, down, scores))
    for gradient, tensor in zip(gradients, (x, up, down, scores), strict=True):
        assert gradient.shape == tensor.shape
        assert torch.count_nonzero(gradient) == 0


@pytest.mark.parametrize("wrong_geometry", [True, False])
def test_fixed_routes_reject_wrong_bank_geometry_or_layout_before_native_metadata(wrong_geometry):
    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    up, down, _ = banks(e=4 if wrong_geometry else 8, dtype=x.dtype)
    if not wrong_geometry:
        # Square matrices keep their shape after transpose, isolating the stride check.
        down = down.transpose(-1, -2)
    routes = LogicalRoutes(torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int64))
    backend = FusedBackend(x.device, x.dtype, (8, 128, 128))
    with pytest.raises(UnsupportedProfileError):
        backend.experts(x, up, down, routes)


@pytest.mark.parametrize("change", ["sigmoid", "bias", "router", "bank", "shared", "dtype", "k"])
def test_rejects_unsupported_profile_at_prepare(change):
    up, down, router = banks()
    config = NullExpertConfig(8, 8, 4)
    kwargs = {}
    if change == "sigmoid":
        config = NullExpertConfig(8, 8, 4, score_function="sigmoid")
    elif change == "bias":
        config = NullExpertConfig(8, 8, 4, uses_expert_bias=True)
        kwargs["expert_bias"] = torch.zeros(9)
    elif change == "router":
        router = router[:-1]
    elif change == "bank":
        down = down[:, :-1]
    elif change == "shared":
        config = NullExpertConfig(8, 8, 4, shared_expert_mode="ungated_additive")
    elif change == "k":
        config = NullExpertConfig(8, 8, 9)
    with pytest.raises(UnsupportedProfileError):
        MoE(config, up, down, router, **kwargs)


@pytest.mark.parametrize(
    ("activation", "gate_fn", "shift"),
    [
        ("swiglu", nn.functional.silu, 0),
        ("swiglu-tanh", lambda x: 0.5 * x * (1 + torch.tanh(0.5 * x)), 0),
        ("swiglu_oai", lambda x: x * torch.sigmoid(1.702 * x), 1),
        ("swiglu_oai-tanh", lambda x: 0.5 * x * (1 + torch.tanh(0.851 * x)), 1),
        ("reglu", torch.relu, 0),
        ("geglu", lambda x: nn.functional.gelu(x, approximate="tanh"), 0),
        ("glu", torch.sigmoid, 0),
    ],
)
def test_pretrained_activation_output_and_gradients(activation, gate_fn, shift):
    # Two real experts win on the first two tokens; both null slots win on the third.
    up, down, router = banks(2, 2, 3, torch.float64)
    router[:] = torch.tensor([[1, 0], [2, 0], [-1, 0]])
    layer = MoE.from_pretrained(
        up * 50,
        down * 50,
        router[:2],
        top_k=2,
        num_null_slots=2,
        null_row=router[2:],
        activation=activation,
        backend="reference",
    )
    x = torch.tensor([[1, 1], [1, -2], [-1, 2]], dtype=torch.float64, requires_grad=True)
    actual = layer(x).output
    gate, value = (x[:2] @ layer.up.mT).chunk(2, dim=-1)
    outputs = (gate_fn(gate) * (value + shift)) @ layer.down.mT
    scores = (x[:2] @ layer.router_weight[:2].T).softmax(-1)
    expected = torch.einsum("te,etd->td", scores, outputs)
    torch.testing.assert_close(actual[:2], expected)
    assert torch.count_nonzero(actual[2]) == 0
    inputs = (x, layer.up, layer.down, layer.router_weight)
    actual_grads = torch.autograd.grad(actual.sum(), inputs)
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize(
    "gate",
    [
        nn.Sequential(nn.Linear(2, 1, bias=False), nn.Flatten(0)),
        nn.Linear(2, 2, bias=False),
        nn.Linear(1, 1, bias=False),
        nn.Linear(2, 1),
        nn.Linear(2, 1, bias=False, dtype=torch.float64),
    ],
)
def test_invalid_shared_projection_fails_at_construction(gate):
    up, down, router = banks(2, 2, 3)
    config = NullExpertConfig(2, 2, 1, shared_expert_mode="sigmoid_gated_additive")
    with pytest.raises(UnsupportedProfileError, match="shared_gate"):
        SharedExpert(up[0], down[0], gate=gate)
    with pytest.raises(UnsupportedProfileError, match="shared_gate"):
        MoE(config, up, down, router, backend="reference", shared_expert=nn.Identity(), shared_gate=gate)


def test_shared_gate_cannot_be_applied_twice():
    up, down, router = banks(2, 2, 3)
    gate = nn.Linear(2, 1, bias=False)
    shared = SharedExpert(up[0], down[0], gate=gate)
    with pytest.raises(UnsupportedProfileError, match="not both"):
        MoE.from_pretrained(
            up,
            down,
            router[:-1],
            top_k=1,
            num_null_slots=2,
            shared_expert=shared,
            shared_gate=gate,
            backend="reference",
        )


@pytest.mark.parametrize("mode", ["absent", "ungated_additive", "sigmoid_gated_additive"])
def test_explicit_reference_matches_direct_layer_and_all_grads(mode):
    torch.manual_seed(42)
    config = NullExpertConfig(3, 4, 3, route_scale=0.7, shared_expert_mode=mode)
    up, down, router = banks(3, 8, 12)
    shared = nn.Linear(8, 8, bias=False) if mode != "absent" else None
    gate = nn.Linear(8, 1, bias=False) if mode == "sigmoid_gated_additive" else None
    layer = MoE(config, up, down, router, backend="reference", shared_expert=shared, shared_gate=gate)
    # Rebuild the shared branch and auxiliary objective separately so a dropped autograd edge is visible.
    oracle = copy.deepcopy(layer)
    x = torch.randn(5, 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    got = layer(x, collect_router_statistics=True)
    logits = torch.nn.functional.linear(ref_x, oracle.router_weight)
    routes = route_reference(logits, config)
    expected = gated_experts(ref_x, oracle.up, oracle.down, routes, 3)
    if oracle.shared_expert is not None:
        shared_out = oracle.shared_expert(ref_x)
        if oracle.shared_gate is not None:
            shared_out = shared_out * torch.sigmoid(oracle.shared_gate(ref_x))
        expected = expected + shared_out
    lb, z = auxiliary_losses(logits, routes, config)
    torch.testing.assert_close(got.output, expected)
    balance, z_loss = auxiliary_losses_from_statistics(got.router_statistics)
    loss = got.output.square().sum() + 0.03 * balance + 0.02 * z_loss
    ref_loss = expected.square().sum() + 0.03 * lb + 0.02 * z
    loss.backward()
    ref_loss.backward()
    torch.testing.assert_close(x.grad, ref_x.grad)
    for (name, p), (ref_name, q) in zip(layer.named_parameters(), oracle.named_parameters(), strict=True):
        assert name == ref_name
        torch.testing.assert_close(p.grad, q.grad)


def test_singleton_task_router_gradient_zero_but_auxiliary_not_zero():
    # One surviving route has weight 1 regardless of its logit; only auxiliary terms can train the router.
    config = NullExpertConfig(2, 2, 1)
    up, down, router = banks(2, 4, 8)
    router.zero_()
    router[0, 0] = 2
    layer = MoE(config, up, down, router, backend="reference")
    x = torch.ones(2, 4, requires_grad=True)
    result = layer(x, collect_router_statistics=True)
    result.output.sum().backward(retain_graph=True)
    assert torch.count_nonzero(layer.router_weight.grad) == 0
    assert torch.count_nonzero(layer.up.grad) > 0
    layer.zero_grad(set_to_none=True)
    balance, z_loss = auxiliary_losses_from_statistics(result.router_statistics)
    (balance + z_loss).backward()
    assert torch.count_nonzero(layer.router_weight.grad[-1]) > 0


def test_task_only_training_matches_auxiliary_enabled_output_and_gradients():
    up, down, router = banks(2, 4, 8)
    router.zero_()
    router[:, 0] = torch.tensor([2.0, 1.0, -2.0])
    layer = MoE(NullExpertConfig(2, 2, 2), up, down, router, backend="reference")
    x = torch.ones(2, 4, requires_grad=True)
    inputs = (x, layer.router_weight, layer.up, layer.down)
    task_only = layer(x)
    with_statistics = layer(x, collect_router_statistics=True)
    assert task_only.router_statistics is None
    assert with_statistics.router_statistics is not None
    assert torch.equal(task_only.output, with_statistics.output)
    gradients = torch.autograd.grad(task_only.output.sum(), inputs)
    expected = torch.autograd.grad(with_statistics.output.sum(), inputs)
    assert torch.count_nonzero(gradients[1]) > 0
    for actual, wanted in zip(gradients, expected, strict=True):
        assert torch.equal(actual, wanted)


def test_reference_bias_shape_and_explicit_sigmoid_are_supported():
    config = NullExpertConfig(2, 3, 3, score_function="sigmoid", uses_expert_bias=True)
    layer = MoE(config, *banks(2, 4, 8), backend="reference", expert_bias=torch.tensor([0.2, -0.1]))
    result = layer(torch.ones(3, 4, requires_grad=True), collect_router_statistics=True)
    balance, z_loss = auxiliary_losses_from_statistics(result.router_statistics)
    (result.output.sum() + balance + z_loss).backward()
    assert layer.router_weight.grad is not None


def test_from_pretrained_keeps_owners_and_resumes_through_step_save_reload(tmp_path):
    torch.manual_seed(42)
    up, down, router = banks(3, 8, 12)
    up, down, real_router = nn.Parameter(up), nn.Parameter(down), router[:-1].clone()
    shared, gate = nn.Linear(8, 8, bias=False), nn.Linear(8, 1, bias=False)
    options = {"top_k": 3, "num_null_slots": 4, "backend": "reference"}
    layer = MoE.from_pretrained(up, down, real_router, shared_expert=shared, shared_gate=gate, **options)
    assert layer.up is up
    assert layer.down is down
    assert layer.shared_expert is shared
    assert layer.shared_gate is gate
    assert layer.state_dict(keep_vars=True)["shared_gate.weight"] is gate.weight
    assert layer.config == NullExpertConfig(3, 4, 3, shared_expert_mode="sigmoid_gated_additive")
    assert layer.router_weight.is_leaf
    assert layer.router_weight.data_ptr() != real_router.data_ptr()
    assert torch.equal(layer.router_weight, torch.cat((real_router, mean_null_row(real_router))))

    x = torch.randn(5, 8)

    def step(module, optimizer):
        optimizer.zero_grad(set_to_none=True)
        result = module(x, collect_router_statistics=True)
        balance, z_loss = auxiliary_losses_from_statistics(result.router_statistics)
        (result.output.square().sum() + 0.03 * balance + 0.02 * z_loss).backward()
        optimizer.step()

    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9)
    pretrained = real_router.clone()
    step(layer, optimizer)
    assert torch.equal(real_router, pretrained)
    assert not torch.equal(layer.router_weight[-1:], mean_null_row(real_router))

    path = tmp_path / "step.pt"
    state = {
        "config": dataclasses.asdict(layer.config),
        "up": layer.up.detach(),
        "down": layer.down.detach(),
        "router": layer.router_weight.detach(),
        "shared": shared.state_dict(),
        "shared_gate": gate.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(state, path)
    # A resumed router already owns its trained null row; converting it again would add another.
    state = torch.load(path, weights_only=True)
    with pytest.raises(UnsupportedProfileError, match=r"real \[E,D\] router"):
        MoE.from_pretrained(state["up"], state["down"], state["router"], **options)
    resumed_shared, resumed_gate = nn.Linear(8, 8, bias=False), nn.Linear(8, 1, bias=False)
    resumed_shared.load_state_dict(state["shared"])
    resumed_gate.load_state_dict(state["shared_gate"])
    resumed = MoE(
        NullExpertConfig(**state["config"]),
        state["up"],
        state["down"],
        state["router"],
        backend="reference",
        shared_expert=resumed_shared,
        shared_gate=resumed_gate,
    )
    resumed_optimizer = torch.optim.SGD(resumed.parameters(), lr=0.1, momentum=0.9)
    resumed_optimizer.load_state_dict(state["optimizer"])
    step(layer, optimizer)
    step(resumed, resumed_optimizer)
    for p, q in zip(layer.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(p, q)


def test_from_pretrained_casts_calibrated_row_without_copying_banks_or_falling_back():
    up, down, router = banks(dtype=torch.bfloat16)
    real_router = router[:-1]
    row = torch.randn(1, 128, dtype=torch.float64)
    options = {"top_k": 4, "num_null_slots": 8}
    layer = MoE.from_pretrained(up, down, real_router, null_row=row, backend="reference", **options)
    assert layer.config == NullExpertConfig(8, 8, 4)
    assert layer.up.data_ptr() == up.data_ptr()
    assert layer.down.data_ptr() == down.data_ptr()
    assert torch.equal(layer.router_weight[:-1], real_router)
    assert torch.equal(layer.router_weight[-1:], row.to(torch.bfloat16))
    shared = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    ungated = MoE.from_pretrained(up, down, real_router, shared_expert=shared, backend="reference", **options)
    assert ungated.config.shared_expert_mode == "ungated_additive"
    with pytest.raises(BackendUnavailableError):
        MoE.from_pretrained(up, down, real_router, **options)


@pytest.mark.parametrize("change", ["row_shape", "row_nonfinite", "gate_only", "router_dtype"])
def test_from_pretrained_rejects_instead_of_casting_or_inventing(change):
    up, down, router = banks(3, 8, 12)
    router = router[:-1]
    kwargs = {"top_k": 3, "num_null_slots": 4, "backend": "reference"}
    if change == "row_shape":
        kwargs["null_row"] = torch.zeros(8)
    elif change == "row_nonfinite":
        kwargs["null_row"] = torch.full((1, 8), float("nan"))
    elif change == "gate_only":
        kwargs["shared_gate"] = nn.Linear(8, 1, bias=False)
    else:
        router = router.double()
    with pytest.raises(UnsupportedProfileError):
        MoE.from_pretrained(up, down, router, **kwargs)


@pytest.mark.parametrize(("e", "k"), [(32, 10), (32, 16), (64, 16), (128, 16), (160, 16)])
def test_exact_historical_numerical_profiles_warn_without_blocking_preparation(e, k):
    up = torch.empty(e, 1024, 2048, dtype=torch.bfloat16, device="meta")
    down = torch.empty(e, 2048, 512, dtype=torch.bfloat16, device="meta")
    router = torch.empty(e + 1, 2048, dtype=torch.bfloat16, device="meta")
    config = NullExpertConfig(e, 8, k)
    # Meta banks let us reach the independent CUDA requirement without allocating a full layer.
    with (
        pytest.warns(RuntimeWarning),
        pytest.raises(BackendUnavailableError, match="requires CUDA"),
    ):
        MoE(config, up, down, router)


@pytest.mark.parametrize(
    ("e", "d", "f", "k"),
    [
        (32, 2048, 512, 8),
        (32, 2048, 512, 9),
        (64, 2048, 512, 10),
        (128, 2048, 512, 10),
        (160, 2048, 512, 10),
        (32, 2048, 640, 10),
        (256, 2048, 8192, 8),
    ],
)
def test_nearby_and_single_arm_oom_profiles_do_not_trigger_numerical_warning(e, d, f, k):
    up = torch.empty(e, 2 * f, d, dtype=torch.bfloat16, device="meta")
    down = torch.empty(e, d, f, dtype=torch.bfloat16, device="meta")
    router = torch.empty(e + 1, d, dtype=torch.bfloat16, device="meta")
    # A backward OOM is independent of the gradient comparison.
    with (
        warnings.catch_warnings(action="error", category=RuntimeWarning),
        pytest.raises(BackendUnavailableError, match="requires CUDA"),
    ):
        MoE(NullExpertConfig(e, 8, k), up, down, router)
