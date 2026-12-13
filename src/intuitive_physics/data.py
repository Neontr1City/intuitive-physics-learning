"""Analytic events. SI units; hidden parameters stay outside model features."""

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

G = 9.81
MU = (0.1, 0.5)
E = (0.2, 0.9)
PREFIXES = (0, 1, 2, 4, 8)
TASKS = ("slide", "collision_slide", "rebound")
CONDITIONS = ("high", "low")
GENERATOR_VERSION = "analytic-v1"


def outcome(task, speed, threshold, mu, restitution):
    if task == 0:
        return speed**2 / (2 * mu * G) > threshold
    if task == 1:
        return (0.5 * (1 + restitution) * speed) ** 2 / (2 * mu * G) > threshold
    if task == 2:
        return restitution * speed > threshold
    raise ValueError(f"Unknown task: {task}")


def features(task, speed, threshold):
    identity = np.broadcast_to(np.eye(3)[task], (*speed.shape, 3))
    return np.concatenate(
        (identity, (speed / 3)[..., None], np.log1p(threshold)[..., None]), axis=-1
    ).astype(np.float32)


@dataclass
class Episodes:
    context: np.ndarray
    feedback: np.ndarray
    query: np.ndarray
    labels: np.ndarray
    mu: np.ndarray
    restitution: np.ndarray
    context_q: np.ndarray
    query_speed: np.ndarray
    query_threshold: np.ndarray


def generate(seed, n, per_task=24, condition="high"):
    """Shared context template permits matched cross-environment feedback shuffling.

    Calls with the same seed but different conditions share parameters, speeds,
    queries, and random draws. Query shape is [environment, task, event, feature].
    """
    if condition not in ("high", "low", "mixed") or n < 2 or per_task < 1:
        raise ValueError(
            "Need valid condition, at least two episodes and one query per task"
        )
    rng = np.random.default_rng(seed)
    mu = rng.uniform(*MU, n)
    restitution = rng.uniform(*E, n)
    speed = np.broadcast_to(rng.uniform(1, 3, 8), (n, 8)).copy()
    high = np.broadcast_to(rng.uniform(*MU, 8), (n, 8)).copy()
    low = np.broadcast_to(rng.choice([0.08, 0.6], 8), (n, 8)).copy()
    mixed = rng.random(n) < 0.5
    q = high if condition == "high" else low
    if condition == "mixed":
        q = np.where(mixed[:, None], high, low)
    distance = speed**2 / (2 * G * q)
    feedback = outcome(0, speed, distance, mu[:, None], restitution[:, None])
    qs = rng.uniform(1, 3, (n, 3, per_task))
    qt = rng.uniform(*MU, (n, 3, per_task))
    thresholds = qs**2 / (2 * G * qt)
    thresholds[:, 1] *= (0.5 * (1 + np.mean(E))) ** 2
    thresholds[:, 2] = qs[:, 2] * rng.uniform(*E, (n, per_task))
    query = np.stack([features(t, qs[:, t], thresholds[:, t]) for t in range(3)], 1)
    labels = np.stack(
        [
            outcome(t, qs[:, t], thresholds[:, t], mu[:, None], restitution[:, None])
            for t in range(3)
        ],
        1,
    )
    return Episodes(
        features(0, speed, distance),
        feedback.astype(np.float32),
        query,
        labels.astype(np.float32),
        mu,
        restitution,
        q,
        qs,
        thresholds,
    )


def dataset(split, n, per_task, condition):
    """Assemble the original matched 64-environment context groups."""
    groups = [
        generate([split, i], min(64, n - i), per_task, condition)
        for i in range(0, n, 64)
    ]
    return Episodes(
        **{
            f.name: np.concatenate([getattr(d, f.name) for d in groups])
            for f in fields(Episodes)
        }
    )


def validate_episodes(data):
    """Validate serialized data at the boundary used by grouped evaluation."""
    n = len(data.mu)
    if data.query.ndim != 4 or n < 64 or n % 64:
        raise ValueError("Data must contain complete 64-environment groups")
    per_task = data.query.shape[2]
    shapes = {
        "context": (n, 8, 5),
        "feedback": (n, 8),
        "query": (n, 3, per_task, 5),
        "labels": (n, 3, per_task),
        "mu": (n,),
        "restitution": (n,),
        "context_q": (n, 8),
        "query_speed": (n, 3, per_task),
        "query_threshold": (n, 3, per_task),
    }
    for name, shape in shapes.items():
        array = getattr(data, name)
        if (
            per_task < 1
            or array.shape != shape
            or not np.issubdtype(array.dtype, np.number)
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid data array: {name}")
    for name in ("feedback", "labels"):
        if not np.isin(getattr(data, name), [0, 1]).all():
            raise ValueError(f"Expected binary {name}")
    contexts = data.context.reshape(-1, 64, 8, 5)
    if not (contexts == contexts[:, :1]).all():
        raise ValueError("Feedback shuffling requires shared context templates")


def data_fingerprint(data):
    """Hash named array contents, shapes and dtypes, not ZIP timestamps."""
    digest = hashlib.sha256()
    for field in fields(Episodes):
        array = np.ascontiguousarray(getattr(data, field.name))
        header = json.dumps([field.name, array.dtype.str, array.shape])
        digest.update(header.encode("utf-8") + b"\n")
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_episodes(path, data):
    validate_episodes(data)
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream, **{f.name: getattr(data, f.name) for f in fields(Episodes)}
        )


def load_episodes(path):
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {f.name for f in fields(Episodes)}:
            raise ValueError(f"Unexpected dataset fields: {path}")
        data = Episodes(**dict(arrays))
    validate_episodes(data)
    return data


def validate_paired_conditions(pair):
    for name in (
        "mu",
        "restitution",
        "query",
        "labels",
        "query_speed",
        "query_threshold",
    ):
        if not np.array_equal(getattr(pair["high"], name), getattr(pair["low"], name)):
            raise ValueError(f"High/low data are not paired: {name}")


def prepare_dataset(config, output):
    """Write an immutable validation/test bundle using the existing generator."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format_version": 1,
        "generator_version": GENERATOR_VERSION,
        "generator_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "purpose": config.purpose,
        "validation_split": 20,
        "test_split": config.test_split,
        "validation_episodes": config.validation_episodes,
        "episodes": config.episodes,
        "per_task": config.per_task,
        "datasets": {},
    }
    for role, split, n in (
        ("validation", 20, config.validation_episodes),
        ("test", config.test_split, config.episodes),
    ):
        for condition in CONDITIONS:
            name = f"{role}_{condition}"
            data = dataset(split, n, config.per_task, condition)
            save_episodes(output / f"{name}.npz", data)
            manifest["datasets"][name] = {"content_sha256": data_fingerprint(data)}
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def load_dataset_bundle(path, expected=None):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported dataset format")
    if manifest["validation_split"] != 20 or (
        type(manifest["test_split"]) is not int
        or manifest["test_split"] < 0
        or manifest["test_split"] in (10, 20)
    ):
        raise ValueError("Invalid training/validation/test split separation")
    if manifest["purpose"] not in ("research", "engineering"):
        raise ValueError("Invalid dataset purpose")
    if expected is not None:
        for name in ("validation_episodes", "episodes", "per_task", "test_split"):
            if manifest[name] != getattr(expected, name):
                raise ValueError(f"Dataset/config mismatch: {name}")
    loaded = {}
    for role, size in (("validation", "validation_episodes"), ("test", "episodes")):
        pair = {}
        for condition in CONDITIONS:
            name = f"{role}_{condition}"
            data = load_episodes(path / f"{name}.npz")
            if data_fingerprint(data) != manifest["datasets"][name]["content_sha256"]:
                raise ValueError(f"Dataset fingerprint mismatch: {name}")
            if (
                len(data.mu) != manifest[size]
                or data.query.shape[2] != manifest["per_task"]
            ):
                raise ValueError(f"Dataset/manifest size mismatch: {name}")
            pair[condition] = data
        validate_paired_conditions(pair)
        loaded[role] = pair
    return loaded["validation"], loaded["test"], manifest


def oracle_predictions(data, quadrature=256):
    """Uniform mu posterior interval; independent e prior integrated by midpoints."""
    lo = np.full(len(data.mu), MU[0])
    hi = np.full(len(data.mu), MU[1])
    es = E[0] + (np.arange(quadrature) + 0.5) * (E[1] - E[0]) / quadrature
    predictions = []
    for k in range(9):
        if k in PREFIXES:
            p = np.empty_like(data.labels, dtype=np.float64)
            q = data.query_speed[:, 0] ** 2 / (2 * G * data.query_threshold[:, 0])
            p[:, 0] = np.clip((q - lo[:, None]) / (hi - lo)[:, None], 0, 1)
            # Chunk the quadrature to avoid a large environment x query x grid allocation.
            p[:, 1] = 0
            for e in es:
                q = (0.5 * (1 + e) * data.query_speed[:, 1]) ** 2 / (
                    2 * G * data.query_threshold[:, 1]
                )
                p[:, 1] += (
                    np.clip((q - lo[:, None]) / (hi - lo)[:, None], 0, 1) / quadrature
                )
            ratio = data.query_threshold[:, 2] / data.query_speed[:, 2]
            p[:, 2] = np.clip((E[1] - ratio) / (E[1] - E[0]), 0, 1)
            predictions.append(p)
        if k < 8:
            success = data.feedback[:, k].astype(bool)
            hi = np.where(success, np.minimum(hi, data.context_q[:, k]), hi)
            lo = np.where(~success, np.maximum(lo, data.context_q[:, k]), lo)
    return np.stack(predictions, 1)
