from dataclasses import replace
import subprocess

import pytest

from worlds.curriculum import Task
from worlds.distance_reward import DistancePythonEvaluator,shape_evaluation
from worlds.python_world import PythonEvaluator


def task():
    cases=tuple((x,x+1) for x in (-9,-4,0,7,21))
    return Task(2,'increment',cases[:3],cases,((101,102),))


def test_distance_rewards_near_output_preserves_exact_success_and_hidden_evaluation():
    evaluator=DistancePythonEvaluator(max_tokens=16);t=task()
    near=evaluator.evaluate(['INPUT','OUTPUT','STOP'],t)
    far=evaluator.evaluate(['CONST_0','OUTPUT','STOP'],t)
    assert near.reward==pytest.approx(-.45) and near.output_proximity==.5
    assert far.reward<near.reward<0 and near.tests_passed==far.tests_passed==0
    correct=evaluator.evaluate(['INPUT','CONST_1','ADD','OUTPUT','STOP'],t)
    assert correct.success and correct.reward==1 and correct.output_proximity==1
    hidden=evaluator.evaluate(['INPUT','OUTPUT','STOP'],t,hidden=True)
    assert hidden==PythonEvaluator(max_tokens=16).evaluate(['INPUT','OUTPUT','STOP'],t,hidden=True)
    assert hidden.reward==-.5 and hidden.output_proximity==0


def test_distance_keeps_invalid_no_output_and_timeout_penalties(monkeypatch):
    evaluator=DistancePythonEvaluator(max_tokens=16);original=PythonEvaluator(max_tokens=16);t=task()
    for program in (['OUTPUT','STOP'],['STOP'],['INPUT'],['arbitrary_source']):
        assert evaluator.evaluate(program,t)==original.evaluate(program,t)
    def timeout(*args,**kwargs):raise subprocess.TimeoutExpired('worker',3)
    monkeypatch.setattr('worlds.python_world.subprocess.run',timeout)
    evaluation=evaluator.evaluate(['INPUT','OUTPUT','STOP'],t)
    assert evaluation.status=='timeout' and evaluation.reward==-1 and evaluation.output_proximity==0


def test_distance_bonus_is_bounded_wrong_partial_success_negative_and_input_immutable():
    t=task();base=PythonEvaluator(max_tokens=16).evaluate(['CONST_1','OUTPUT','STOP'],t)
    shaped=shape_evaluation(base,t.tests)
    assert 0<=shaped.reward-base.reward<=.1 and shaped.reward<0
    assert base.reward==pytest.approx(-.42) and base.output_proximity==0
    for n in (1,5,32):
        results=tuple(dict(status='ok',output=0) for _ in range(n))
        cases=tuple((i,int(i==n-1)) for i in range(n))
        fraction=(n-1)/n
        fake=replace(base,results=results,tests_passed=n-1,tests_total=n,pass_fraction=fraction,
                     success=False,reward=-.1-.4*(1-fraction))
        assert shape_evaluation(fake,cases).reward<0
    with pytest.raises(ValueError):shape_evaluation(base,())
