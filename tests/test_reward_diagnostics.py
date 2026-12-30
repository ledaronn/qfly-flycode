import copy

import numpy as np
import pytest

from flycore.readout import RewardReadout
from flycore.reward_diagnostics import update_diagnostics


def test_reward_diagnostics_positive_and_negative_steps_preserve_parent():
    policy=RewardReadout(2,2,entropy_bonus=0)
    trace=[dict(activity=[.2,.8],mask=[True,True],action=0)]
    snapshot=copy.deepcopy(vars(policy))
    positive,good=update_diagnostics(policy,trace,1)
    negative,bad=update_diagnostics(policy,trace,-1)
    assert good['effects']['actual']>0 and bad['effects']['actual']<0
    assert positive.updates==negative.updates==1 and policy.updates==0
    for key,value in snapshot.items():
        if isinstance(value,np.ndarray):np.testing.assert_array_equal(getattr(policy,key),value)
        else:assert getattr(policy,key)==value
    assert good['effects']['entropy_only']==0
    assert good['bias_step_norm']>0 and good['neural_step_norm']>0


def test_negative_absolute_reward_can_reinforce_relative_improvement_and_compete_with_another_anchor():
    policy=RewardReadout(2,2,entropy_bonus=0)
    policy.baseline=-.6
    trace=[dict(activity=[0,0],mask=[True,True],action=0)]
    other=[dict(activity=[0,0],mask=[True,True],action=1)]
    _,result=update_diagnostics(policy,trace,-.5,{'other':other})
    assert result['advantage']==pytest.approx(.1) and result['negative_reward_positive_advantage']
    assert result['effects']['actual']>0 and result['anchor_effects']['other']<0
    assert result['neural_step_norm']==0 and result['effects']['neural_only']==0
    assert policy.baseline==-.6


def test_forced_syntax_has_zero_update_and_invalid_record_is_atomic():
    policy=RewardReadout(2,2)
    trace=[dict(activity=[.2,.8],mask=[True,False],action=0)]
    _,result=update_diagnostics(policy,trace,1)
    assert result['metrics']['weight_step_norm']==0 and result['effects']['actual']==0
    weights=policy.weights.copy()
    with pytest.raises(ValueError):update_diagnostics(policy,[{**trace[0],'action':1}],1)
    with pytest.raises(ValueError):update_diagnostics(policy,trace,float('nan'))
    np.testing.assert_array_equal(policy.weights,weights)
