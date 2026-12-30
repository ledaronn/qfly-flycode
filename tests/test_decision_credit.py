import copy

import numpy as np
import pytest

from flycore.decision_credit import decision_credit
from flycore.readout import RewardReadout
from experiments.decision_credit_study import program_reward,substitution_credit
from worlds.python_worker import ACTIONS


@pytest.mark.parametrize('kl_limit',[None,1e-8])
def test_decision_gradient_decomposition_and_first_order_derivative(kl_limit):
    policy=RewardReadout(2,2,entropy_bonus=.05,temperature=2,max_gradient_norm=.05,max_policy_kl=kl_limit)
    trace=[dict(activity=[.2,.8],mask=[True,True],action=0),
           dict(activity=[.7,.1],mask=[True,True],action=1)]
    weights=policy.weights.copy()
    updated,result=decision_credit(policy,trace,1)
    assert result['step_reconstruction_error']<1e-12 and result['metrics']['gradient_norm']>.05
    if kl_limit is not None:assert result['metrics']['update_scale']<1
    assert updated.updates==1 and policy.updates==0 and policy.decisions==0
    np.testing.assert_array_equal(policy.weights,weights)
    direction=updated.weights-policy.weights
    epsilon=1e-5
    for state,decision in zip(trace,result['decisions']):
        logs=[]
        for sign in (-1,1):
            candidate=copy.deepcopy(policy);candidate.weights+=sign*epsilon*direction
            logs.append(np.log(candidate.distribution(state['activity'])[1][state['action']]))
        assert (logs[1]-logs[0])/(2*epsilon)==pytest.approx(decision['linear_logp_delta'],abs=1e-10)
    np.testing.assert_allclose(result['gradient_gram'],np.asarray(result['gradient_gram']).T)


def test_opposed_decisions_cancel_and_forced_syntax_has_no_gradient():
    policy=RewardReadout(2,2,entropy_bonus=0)
    trace=[dict(activity=[.2,.8],mask=[True,True],action=i) for i in (0,1)]
    trace.append(dict(activity=[.1,.1],mask=[True,False],action=0))
    _,result=decision_credit(policy,trace,1)
    assert result['gradient_gram'][0][1]<0
    for decision in result['decisions'][:2]:
        assert decision['own_linear_effect']>0 and decision['other_linear_effect']<0
        assert decision['actual_logp_delta']==0
    assert result['decisions'][2]['forced'] and result['decisions'][2]['gradient_norm']==0
    with pytest.raises(ValueError):decision_credit(policy,trace,float('nan'))
    assert policy.updates==0


def test_local_substitution_uses_training_cases_and_excludes_syntax():
    program=['CONST_1','CONST_0','ADD','OUTPUT','STOP']
    policy=RewardReadout(2,8)
    masks=[[t in ('INPUT','CONST_0','CONST_1') for t in ACTIONS],
           [t in ('INPUT','CONST_0','CONST_1','OUTPUT') for t in ACTIONS],
           [t in ('ADD','SUB','MUL') for t in ACTIONS],
           [t=='OUTPUT' for t in ACTIONS],[t=='STOP' for t in ACTIONS]]
    trace=[dict(activity=[.2,.8],mask=m,action=ACTIONS.index(t)) for t,m in zip(program,masks)]
    original=copy.deepcopy(trace);weights=policy.weights.copy()
    base,rows=substitution_credit(policy,trace,program,'increment')
    assert base==pytest.approx(-.42) and program_reward(['INPUT','CONST_1','ADD','OUTPUT','STOP'],'increment')==1
    assert [r['position'] for r in rows]==[0,1,2]
    assert rows[0]['local_difference']>0 and rows[0]['worse_alternative']
    assert 'OUTPUT' not in rows[1]['rewards'] and rows[1]['family_probability']==pytest.approx(.75)
    assert trace==original and policy.updates==0
    np.testing.assert_array_equal(policy.weights,weights)
    with pytest.raises(ValueError):substitution_credit(policy,trace,program[:-1],'increment')
