import numpy as np
import pytest

from experiments.connectome_signal_probe import select_top_anova_f, select_top_variance, score_features


def test_select_top_variance_is_label_free_and_deterministic():
    x = np.array([[0.0, 1.0, 0.5, 2.0], [0.0, 2.0, 0.5, -2.0], [0.0, 3.0, 0.5, 2.0]])
    top2 = select_top_variance(x, 2)
    assert list(top2) == [3, 1]
    with pytest.raises(ValueError):
        select_top_variance(x, 0)
    with pytest.raises(ValueError):
        select_top_variance(x, 5)


def test_select_top_anova_f_picks_class_separating_columns():
    rng = np.random.default_rng(7)
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    noise = rng.normal(0, 5.0, size=(8, 3))
    signal = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])[:, None]
    x = np.hstack([noise, signal])
    top1 = select_top_anova_f(x, labels, 1)
    assert list(top1) == [3]


def test_score_features_recovers_separable_classes():
    labels = np.array([0, 1, 2, 3] * 4)
    x = np.eye(4)[labels]
    res = score_features(x, labels, x, labels, alpha=1.0)
    assert res["accuracy"] == 1.0 and res["correct"] == len(labels)
