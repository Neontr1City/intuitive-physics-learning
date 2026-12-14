"""State swaps, probe splits and gate timing."""

import numpy as np
import pytest
import torch
from memory_slots import Slots
from memory_trace import I, J, VideoMemory, advance, initial, make_bank, recall, run
from memory_transfer import transfer


@pytest.mark.parametrize("name", ["slots", "gated_node", "gru"])
def test_unroll_and_swap(name):
    torch.set_num_threads(1)
    torch.manual_seed(10)
    model = Slots() if name == "slots" else VideoMemory(name)
    x, q, y, _, _ = make_bank(32, 411)
    h = x[:, :8, 0]
    state = initial(model, len(x))
    for code in model.encoder(h).unbind(1):
        state = advance(model, state, code)
    expected = model(h, q)[0][:, -1]
    torch.testing.assert_close(
        model.readout(torch.cat((q, state[:, -24:]), 1))[:, 0], expected
    )
    same = state.repeat_interleave(9, dim=0)
    result = recall(model, same, model.encoder(x), q, y)
    np.testing.assert_allclose(result["gap"], 0)
    np.testing.assert_allclose(result["shift"], 0, atol=1e-6)


def test_old_and_middle_independent():
    np.testing.assert_array_equal(np.bincount(I * 3 + J), np.ones(9))


def test_stage_isolation():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = VideoMemory("gated_node").eval().requires_grad_(False)
    model.cell.gate.weight.normal_(0, 0.2)
    data = make_bank(90, 231)
    plain = run(model, data, 45)
    late = run(model, data, 45, "read", torch.zeros(24))
    delay = run(model, data, 45, "delay", torch.zeros(24))
    np.testing.assert_array_equal(plain["0__old"], delay["0__old"])
    np.testing.assert_array_equal(plain["3__old"], late["3__old"])
    assert not np.allclose(plain["3__shift"], late["3__shift"])
    x = transfer(model, data, 45)
    np.testing.assert_array_equal(x["0__refit"], x["0__fixed"])
    np.testing.assert_array_equal(x["3__refit"], plain["3__old"])
