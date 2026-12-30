import copy

import numpy as np
import pytest

from flycore.readout import RewardReadout
from flycore.self_imitation import reinforce_success,trajectory_log_probability


def test_self_imitation_improves_sampled_trace_without_rl_counter_or_trace_changes():
    policy=RewardReadout(2,3,temperature=2)
    rng=np.random.default_rng(7);trace=[]
    for activity,mask in [([.2,.9],[True,False,True]),([.8,.1],[True,True,False])]:
        action=policy.select(activity,rng,mask=np.array(mask))
        trace.append(dict(activity=activity,mask=mask,action=action))
    policy.baseline=.4
    untouched={k:copy.deepcopy(v) for k,v in vars(policy).items() if k!='weights'}
    before=trajectory_log_probability(policy,trace)
    metrics=reinforce_success(policy,trace,learning_rate=.2,max_step_norm=.1)
    assert metrics['before_log_probability']==pytest.approx(before)
    assert metrics['after_log_probability']>before and 0<metrics['weight_step_norm']<=.1+1e-12
    for key,value in untouched.items():
        if isinstance(value,np.ndarray):np.testing.assert_array_equal(getattr(policy,key),value)
        else:assert getattr(policy,key)==value


def test_self_imitation_forced_syntax_has_no_gradient_and_invalid_target_is_atomic():
    policy=RewardReadout(2,3)
    weights=policy.weights.copy()
    trace=[dict(activity=[.2,.7],mask=[False,True,False],action=1)]
    metrics=reinforce_success(policy,trace)
    assert metrics['weight_step_norm']==0 and metrics['after_log_probability']==0
    trace.append(dict(activity=[.2,.7],mask=[False,True,False],action=2))
    with pytest.raises(ValueError):reinforce_success(policy,trace)
    np.testing.assert_array_equal(policy.weights,weights)
    for rate in (0,-1,float('inf')):
        with pytest.raises(ValueError):reinforce_success(policy,trace[:1],learning_rate=rate)
