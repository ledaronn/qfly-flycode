import numpy as np
import pytest

from flycore.readout import RewardReadout


def test_greedy_selects_allowed_maximum_without_rng_or_learning_trace():
    class NoSampling:
        def choice(self,*args,**kwargs):raise AssertionError('greedy must not sample')
    policy=RewardReadout(2,3)
    policy.weights[:,-1]=[10,2,2]
    mask=np.array([False,True,True])
    for temperature in (2.,.5):
        policy.temperature=temperature
        assert policy.select([.2,.8],NoSampling(),mask=mask,deterministic=True)==1
    assert policy.decisions==0 and policy.updates==0 and not policy.eligibility.any()
    policy.weights[:,-1]=[0,2,1]
    policy.temperature=2;wide=policy.distribution([.2,.8])[1]
    policy.temperature=.5;cool=policy.distribution([.2,.8])[1]
    assert np.argmax(wide)==np.argmax(cool)==1 and cool[1]>wide[1]
    with pytest.raises(ValueError):policy.distribution([.2,.8],np.zeros(3,dtype=bool))
