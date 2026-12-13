import numpy as np
import pytest
import torch

from intuitive_physics.data import dataset
from intuitive_physics.diagnose import trace_updates
from intuitive_physics.experiment import tensors
from intuitive_physics.models.learner import Learner


@pytest.mark.parametrize("seed", [0, 1])
def test_controls_share_initial_function_and_common_parameters(seed):
    torch.set_num_threads(2)
    models = {}
    for kind in ("node", "half_node", "constant_node", "gated_node", "additive_node"):
        torch.manual_seed(seed)
        models[kind] = Learner(kind)
    inputs = tensors(dataset(20, 64, 2, "high"))
    base = models["node"]
    for kind, extra in (
        ("half_node", 0),
        ("constant_node", 32),
        ("gated_node", 2080),
        ("additive_node", 2080),
    ):
        model = models[kind]
        for name, value in base.state_dict().items():
            assert torch.equal(value, model.state_dict()[name])
        assert sum(p.numel() for p in model.parameters()) == 15489 + extra
        assert model.update.evaluations_per_event == 4
        torch.testing.assert_close(
            model(*inputs), models["half_node"](*inputs), rtol=0, atol=0
        )
    assert not torch.equal(base(*inputs), models["half_node"](*inputs))


def test_additive_branch_can_drive_a_zero_field_and_uses_all_rk4_stages():
    model = Learner("additive_node", state_dim=3, node_substeps=2)
    update = model.update
    assert not update.has_modulation and update.gate_evaluations_per_event == 0
    with torch.no_grad():
        for parameter in update.parameters():
            parameter.zero_()
        update.additive.weight[:, 3:].copy_(torch.eye(3))
    evidence = torch.tensor([[0.3, -0.5, 0.0]])
    state = torch.ones_like(evidence)
    calls = []
    hook = update.additive.register_forward_hook(
        lambda module, inputs, output: calls.append(inputs[0].detach())
    )
    try:
        result = update(state, evidence)
    finally:
        hook.remove()
    assert len(calls) == update.additive_evaluations_per_event == 8
    assert not torch.equal(calls[0], calls[1])
    torch.testing.assert_close(result, state + 0.5 * evidence.tanh())
    result.sum().backward()
    assert update.additive.weight.grad.abs().sum() > 0
    assert update.additive.bias.grad.abs().sum() > 0


def test_constant_gate_learns_but_remains_independent_of_input_and_event():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    model = Learner("constant_node")
    data = dataset(20, 64, 2, "high")
    inputs = tensors(data)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model(*inputs)[:, -1].square().mean().backward()
    logits = model.update.constant_gate_logits
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(logits.detach(), torch.zeros_like(logits))
    a, b = torch.randn(9, 64), torch.randn(9, 64) * 100
    torch.testing.assert_close(model.update.gate_values(a), model.update.gate_values(b))
    trace = trace_updates(model, data)
    expected = np.broadcast_to(logits.detach().sigmoid().numpy(), (64, 8, 32))
    np.testing.assert_array_equal(trace["event_start_gate"], expected)
    with torch.no_grad():
        logits.fill_(-100)
    torch.testing.assert_close(
        model(*inputs), model(*inputs, frozen=True), atol=1e-7, rtol=0
    )


def test_fixed_scale_is_applied_inside_every_rk4_stage():
    torch.manual_seed(7)
    model = Learner("half_node")
    z, evidence = torch.randn(3, 32), torch.randn(3, 32)

    def half_field(state):
        value = torch.cat((state, evidence), -1)
        for layer in range(4):
            value = model.update[layer](value)
        return value * 0.5

    a = half_field(z)
    b = half_field(z + a / 2)
    c = half_field(z + b / 2)
    d = half_field(z + c)
    expected = z + (a + 2 * b + 2 * c + d) / 6
    torch.testing.assert_close(model.update(z, evidence), expected, rtol=0, atol=0)
    assert model.update.gate_evaluations_per_event == 0


@pytest.mark.parametrize("base", ["node", "euler"])
def test_gate_can_freeze_or_recover_baseline_with_identical_common_parameters(base):
    torch.set_num_threads(2)
    torch.manual_seed(8)
    original = Learner(base)
    torch.manual_seed(8)
    gated = Learner("gated_" + base)
    for name, value in original.state_dict().items():
        assert torch.equal(value, gated.state_dict()[name])
    assert gated.update.evaluations_per_event == 4
    assert (
        sum(p.numel() for p in gated.parameters())
        - sum(p.numel() for p in original.parameters())
        == 2080
    )
    data = dataset(20, 64, 2, "high")
    inputs = tensors(data)
    trace = trace_updates(gated, data)
    np.testing.assert_array_equal(trace["event_start_gate"], np.full((64, 8, 32), 0.5))
    with torch.no_grad():
        gated.update.gate.bias.fill_(-100)
    torch.testing.assert_close(
        gated(*inputs), gated(*inputs, frozen=True), atol=1e-7, rtol=0
    )
    with torch.no_grad():
        gated.update.gate.bias.fill_(100)
    torch.testing.assert_close(gated(*inputs), original(*inputs), atol=0, rtol=0)
