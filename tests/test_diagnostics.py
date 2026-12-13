import numpy as np
import pytest
import torch

from intuitive_physics.data import PREFIXES, dataset
from intuitive_physics.diagnose import trace_updates
from intuitive_physics.experiment import episode_scores, predict
from intuitive_physics.models import MODEL_KINDS
from intuitive_physics.models.learner import Learner


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_traces_match_evaluation_and_keep_weights_and_query_isolation(kind):
    torch.set_num_threads(2)
    torch.manual_seed(3)
    model = Learner(kind)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    data = dataset(20, 128, 2, "high")
    for mode in ("correct", "frozen", "shuffled"):
        trace = trace_updates(model, data, mode)
        expected = episode_scores(predict(model, data, mode), data.labels)
        np.testing.assert_allclose(
            trace["brier"][:, PREFIXES], expected, atol=1e-7, rtol=0
        )
        assert np.isfinite(trace["information_nats"]).all()
        assert (trace["information_nats"] >= 0).all()
        if mode == "frozen":
            assert not trace["state_step_l2"].any()
            assert not trace["prediction_drift_mae"].any()
    correct = trace_updates(model, data)
    data.labels = 1 - data.labels
    changed_labels = trace_updates(model, data)
    for field in ("states", "prediction_step_mae", "prediction_drift_mae"):
        np.testing.assert_array_equal(correct[field], changed_labels[field])
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    low = trace_updates(model, dataset(20, 64, 2, "low"))
    assert not low["information_nats"].any()
