import numpy as np
import pytest

from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace
from flycore.role_readout import expand_role_readout,role_features


def test_routing_preserves_initial_policy_feature_norm_bias_and_counters():
    source=RewardReadout(8,8,temperature=2)
    source.weights[:]=np.random.default_rng(17).normal(size=(8,9))
    source.baseline=.3;source.updates=200
    activity=np.linspace(0,1,8)
    expected=source.distribution(activity)[1]
    shared=expand_role_readout(source,'shared');roles=expand_role_readout(source,'roles')
    for position in (0,1,4):
        control=role_features(activity,position,'shared');candidate=role_features(activity,position)
        assert np.linalg.norm(control)==pytest.approx(np.linalg.norm(candidate))
        for policy,features in [(shared,control),(roles,candidate)]:
            np.testing.assert_allclose(policy.distribution(features)[1],expected,rtol=0,atol=1e-15)
            assert policy.baseline==.3 and policy.updates==200 and not policy.include_bias
        zero=role_features(activity,position,zero_neural=True)
        assert zero.sum()==1 and np.count_nonzero(zero)==1
        swapped=role_features(activity,position,swap=True)
        np.testing.assert_array_equal(candidate[:9],swapped[9:])
        np.testing.assert_array_equal(candidate[9:],swapped[:9])
    assert source.weights.shape==(8,9) and source.include_bias


def test_routing_separates_opposed_decision_gradients_and_rejects_pending_trace():
    source=RewardReadout(8,8,entropy_bonus=0)
    dots={}
    for mode in ('roles','shared'):
        expanded=expand_role_readout(source,mode)
        gradients=[]
        for position,action in enumerate((0,1)):
            trace=[dict(activity=role_features(np.full(8,.5),position,mode),mask=[True]*8,action=action)]
            gradients.append(record_trace(expanded,trace).eligibility)
        dots[mode]=float(np.sum(gradients[0]*gradients[1]))
    assert dots['roles']==0 and dots['shared']<0
    source.select(np.zeros(8),np.random.default_rng(2))
    with pytest.raises(ValueError):expand_role_readout(source)
    with pytest.raises(ValueError):role_features(np.zeros(8),-1)
    with pytest.raises(ValueError):role_features(np.full(8,2),0)
