import numpy as np
import torch

from intuitive_physics.video.motion import cases, predict, representation
from intuitive_physics.video.motion_report import align, score
from intuitive_physics.video.train import VideoMemory


def test_intervention_pairs_and_endpoint_chance():
    data, cuts = cases(64, 813)
    for j, role in enumerate(("stable", "switch")):
        h, q, y = data["matched"][j]
        for pair in data.values():
            assert torch.equal(pair[j][1], q)
            assert torch.equal(pair[j][2], y)
        assert not torch.equal(h[::2], h[1::2])
        ends = representation(h, "ends")
        assert torch.equal(ends[::2], ends[1::2])
        labels = align(y.numpy(), cuts, role)
        mask = labels[:, 0, 0] != labels[:, 1, 0]
        assert mask.any()
        _, acc = score(align(ends[..., 1].numpy(), cuts, role), labels, mask)
        assert (acc == 0.5).all()
        if role == "switch":
            np.testing.assert_array_equal(
                labels[:, 0, 0], data["matched"][0][2][1::2, 0]
            )


def test_residual_invariant_to_position_and_linear_drift():
    pixels = torch.zeros(2, 1, 5, 32)
    for i, x in enumerate([2, 7, 11, 14, 16]):
        pixels[0, 0, i, x] = 1
        pixels[1, 0, i, x + 3 + i] = 1
    r = representation(pixels.flatten(-2), "residual")
    assert r[0].abs().sum() > 0
    torch.testing.assert_close(r[0], r[1])


def test_reset_is_latest_clip_only():
    data, _ = cases(4, 91)
    model = VideoMemory("gated_node")
    h, q, y = data["original"][0]
    normal, reset = predict(model, "residual", (h, q, y))
    np.testing.assert_allclose(normal[:, 0], reset[:, 0], atol=1e-6)
    h[:, :-1] = h[:, :-1].flip(1)
    _, other = predict(model, "residual", (h, q, y))
    np.testing.assert_array_equal(reset[:, -1], other[:, -1])
