import numpy as np
import pytest

from flycore.readout import RewardReadout
from flycore.task_reward_reference import TaskRewardReference


def test_task_means_are_independent_and_do_not_enter_action_distribution():
    policy=RewardReadout(2,2,entropy_bonus=0)
    policy.baseline=.3
    critic=TaskRewardReference(('a','b'),policy.baseline,.05)
    rng=np.random.default_rng(7)
    _,before=policy.distribution([.2,.8])
    policy.baseline=-10
    np.testing.assert_array_equal(policy.distribution([.2,.8])[1],before)
    policy.select([.2,.8],rng)
    metrics=critic.update_policy(policy,'a',1)
    assert metrics['advantage']==pytest.approx(.7)
    assert critic.baselines==pytest.approx({'a':.335,'b':.3}) and critic.counts=={'a':1,'b':0}
    policy.select([.2,.8],rng)
    metrics=critic.update_policy(policy,'b',-.5)
    assert metrics['advantage']==pytest.approx(-.8)
    assert critic.baselines['a']==pytest.approx(.335) and critic.baselines['b']==pytest.approx(.26)
    assert policy.updates==2 and policy.baseline==critic.baselines['b']
    state=critic.state();state['baselines']['a']=99
    assert critic.baselines['a']==pytest.approx(.335)


def test_invalid_reference_update_preserves_policy_and_critic():
    policy=RewardReadout(2,2)
    critic=TaskRewardReference(('a','b'),.2)
    with pytest.raises(ValueError):critic.update_policy(policy,'a',1)
    policy.select([0,0],np.random.default_rng(1))
    weights=policy.weights.copy();state=critic.state();baseline=policy.baseline
    for task,reward in [('unknown',1),('a',float('nan'))]:
        with pytest.raises(ValueError):critic.update_policy(policy,task,reward)
        np.testing.assert_array_equal(weights,policy.weights)
        assert critic.state()==state and policy.baseline==baseline and policy.updates==0
    for tasks,rate in [((),.05),(('a','a'),.05),(('a',),0)]:
        with pytest.raises(ValueError):TaskRewardReference(tasks,rate=rate)
