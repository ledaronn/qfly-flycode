import numpy as np
import pytest

from flycore.neural_history import NeuralHistory,expand_readout
from flycore.readout import RewardReadout


def test_history_uses_previous_and_first_signals_without_aliases_or_cross_episode_leak():
    history=NeuralHistory(2)
    first=np.array([.1,.2]);history.push(first);first[:]=1
    history.push([.3,.4]);history.push([.5,.6])
    np.testing.assert_allclose(history.features(),[.5,.6,.3,.4,.1,.2])
    np.testing.assert_allclose(history.features('repeat'),[.5,.6]*3)
    before=history.features()
    with pytest.raises(ValueError):history.push([float('nan'),0])
    np.testing.assert_array_equal(history.features(),before)
    history.reset()
    assert history.steps==0 and not history.features().any()


def test_readout_expansion_preserves_initial_probabilities_bias_and_learning_state():
    policy=RewardReadout(8,8,temperature=2,max_policy_kl=.02)
    rng=np.random.default_rng(5);policy.weights[:]=rng.normal(size=(8,9))
    policy.baseline=.4;policy.updates=200
    expanded=expand_readout(policy)
    current=rng.uniform(size=8);mask=np.array([True,False]*4)
    _,original=policy.distribution(current,mask)
    for features in (np.tile(current,3),np.r_[current,rng.uniform(size=16)]):
        _,migrated=expanded.distribution(features,mask)
        np.testing.assert_allclose(migrated,original,rtol=0,atol=1e-15)
    assert expanded.baseline==.4 and expanded.updates==200 and expanded.max_policy_kl==.02
    assert not expanded.weights[:,8:24].any()
    expanded.select(np.tile(current,3),rng,mask=mask)
    expanded.update(1)
    assert expanded.updates==201 and np.isfinite(expanded.weights).all()
    assert policy.updates==200
    policy.select(current,rng,mask=mask)
    with pytest.raises(ValueError):expand_readout(policy)
