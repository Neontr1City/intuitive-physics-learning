"""Eight sliding clips, paired counterfactual surfaces and a collision query."""

import numpy as np
import torch

WIDTH, HEIGHT = 96, 12
STEPS = 8


def render(x, lane, target=None, gate=None):
    """Grayscale sensor. x has dimensions (clips, frames), in pixels."""
    horizontal = np.arange(WIDTH)
    vertical = np.arange(HEIGHT)
    image = np.zeros((*x.shape, HEIGHT, WIDTH), dtype=np.uint8)
    if gate is not None:
        image += (horizontal == gate[:, None])[:, None, None, :].astype("uint8") * 75

    def puck(position, brightness):
        dx = (horizontal - position[..., None]) ** 2
        dy = (vertical - lane[:, None]) ** 2
        mask = dx[..., None, :] + dy[:, None, :, None] <= 4
        np.copyto(image, np.uint8(brightness), where=mask)

    if target is not None:
        puck(target[:, None], 245)
    puck(x, 180)
    return image


def collision_query(a, lanes, rng):
    n = len(lanes)
    # Elastic collision between equal masses. The incoming puck moves along
    # a frictionless launch track. The stationary puck begins on the test surface.
    target = rng.integers(25, 33, n)
    speed = rng.uniform(20, 32, n)
    gate = target + rng.integers(10, 44, n)
    query = render(
        target[:, None] - 4 + speed[:, None] * np.linspace(-0.5, 0, 5),
        lanes,
        target,
        gate,
    )
    labels = speed[:, None] ** 2 / (2 * a) >= (gate - target)[:, None]
    return query, labels


def features(video):
    # Retain time and horizontal image structure, pool across the lane and
    # adjacent columns. No positions, speeds, distances or friction labels.
    return (
        video.reshape(len(video), video.shape[1], HEIGHT, WIDTH // 3, 3).mean(
            axis=(2, 4), dtype=np.float32
        )
        / 60
    )


def make_data(n, seed, noise_levels=None, speed_coupling=None, *, length=4):
    rng = np.random.default_rng(seed)
    a = np.stack([rng.uniform(8, 12, n), rng.uniform(24, 28, n)], axis=1)
    query, label = collision_query(a, rng.integers(3, 9, n), rng)
    clips = []
    t = np.linspace(0, 0.5, 5)
    for slot in range(length):
        start = rng.integers(5, 17, (n, 1, 1))
        speed = rng.uniform(32, 46, (n, 1, 1))
        if speed_coupling is not None:
            # Remain inside the training launch-speed range even at coupling 0.5.
            # At 0.25 both surfaces have identical start and end positions at 0.5 s.
            speed = 38 + (speed - 32) / 7 + speed_coupling * (a[..., None] - 18)
        sigma = 0.55 if noise_levels is None else noise_levels[:, slot, None, None]
        jitter = rng.normal(0, sigma, (n, 1, len(t)))
        x = start + speed * t - 0.5 * a[..., None] * t**2 + jitter
        lanes = np.repeat(rng.integers(3, 9, n), 2)
        clip = render(x.reshape(2 * n, -1), lanes)
        clips.append(features(clip).reshape(2 * n, -1))
    history = np.stack(clips, axis=1)
    questions = np.repeat(features(query).reshape(n, -1), 2, axis=0)
    return tuple(
        torch.from_numpy(z)
        for z in (history, questions, label.ravel().astype("float32"))
    )


def worlds(n, seed, **kwargs):
    video, query, label = make_data(n, seed, length=STEPS, **kwargs)
    return video.reshape(n, 2, STEPS, -1), query, label.reshape(n, 2)


def trace(data, swapped):
    """Switch both directions within each pair, keeping launch and sensor noise fixed."""
    clips, query, labels = data
    mask = torch.tensor(swapped)[:, None, :]
    x = torch.where(mask[..., None], clips.flip(1), clips)
    y = torch.where(mask, labels.flip(1)[..., None], labels[..., None])
    return x.flatten(0, 1), query, y.flatten(0, 1)


def training(seed, switch_rate=0.30):
    rng = np.random.default_rng(15100 + seed)
    n = 2500
    cut = rng.integers(1, STEPS, n)
    cut[rng.random(n) >= switch_rate] = STEPS
    return trace(worlds(n, 15200 + seed), np.arange(STEPS) >= cut[:, None])


def tests(n, seed):
    base = worlds(n, seed)
    cuts = np.random.default_rng(seed + 1).integers(2, 5, n)
    offset = np.arange(STEPS) - cuts[:, None]
    stable = trace(base, np.zeros_like(offset, dtype=bool))
    switched = trace(base, offset >= 0)
    # A misleading recording: identical evidence to a real switch for one
    # clip, with the true query surface unchanged throughout the episode.
    fake, q, _ = trace(base, offset == 0)
    noisy = worlds(n, seed, noise_levels=np.where(offset == 0, 1.8, 0.55))
    assert torch.equal(noisy[1], q) and torch.equal(noisy[2], base[2])
    assert torch.equal(
        noisy[0][offset[:, None, :].repeat(2, 1) != 0],
        base[0][offset[:, None, :].repeat(2, 1) != 0],
    )
    assert torch.equal(
        fake[np.repeat(offset <= 0, 2, axis=0)],
        switched[0][np.repeat(offset <= 0, 2, axis=0)],
    )
    reversed_launch = worlds(n, seed, speed_coupling=0.5)
    assert torch.equal(reversed_launch[1], q) and torch.equal(
        reversed_launch[2], base[2]
    )
    cases = {
        "stable": stable,
        "switch": switched,
        "fake": (fake, q, stable[2]),
        "jitter": (noisy[0].flatten(0, 1), q, stable[2]),
        "twice": trace(
            base,
            np.broadcast_to(
                (np.arange(STEPS) >= 2) & (np.arange(STEPS) < 5), offset.shape
            ),
        ),
        "speed": trace(reversed_launch, offset >= 0),
    }
    return cases, cuts, base[2][:, 0].ne(base[2][:, 1]).numpy()
