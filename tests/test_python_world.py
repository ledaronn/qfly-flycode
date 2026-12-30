import copy
import json
import subprocess
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import yaml

from flycore.flylang import FlyLangVM
from flycore.population import PopulationCore
from worlds.curriculum import Task, curriculum_task
from worlds.python_worker import render_python, execute
from worlds.python_world import PythonCodeWorld, PythonEvaluator
from worlds.python_world import MIXED_KINDS, MIXED_SPLITS, target_for
from experiments.train_mixed_python import WrongExamplesWorld, evaluate_mixed
from experiments.live_fly import handler_for


@pytest.mark.parametrize("program,expected", [
    (["INPUT","OUTPUT","STOP"], [-3,0,7]),
    (["CONST_0","OUTPUT","STOP"], [0,0,0]),
    (["CONST_1","OUTPUT","STOP"], [1,1,1]),
    (["INPUT","CONST_1","ADD","OUTPUT","STOP"], [-2,1,8]),
    (["INPUT","CONST_1","SUB","OUTPUT","STOP"], [-4,-1,6]),
    (["INPUT","INPUT","MUL","OUTPUT","STOP"], [9,0,49]),
])
def test_real_python_matches_arithmetic_and_operand_order(program, expected):
    result = execute(program,[-3,0,7])
    assert [r["output"] for r in result] == expected
    assert all(r["status"] == "ok" for r in result)
    source = render_python(program)
    assert "def solve(x):" in source
    assert "return output" in source


def test_actual_isolated_python_subprocess_evaluates_all_cases():
    evaluator = PythonEvaluator()
    task = curriculum_task(2)
    result = evaluator.evaluate(["INPUT","OUTPUT","STOP"],task)
    assert result.success and result.reward == 1 and result.tests_passed == 5
    assert [r["output"] for r in result.results] == [x for x,_ in task.tests]
    wrong = evaluator.evaluate(["CONST_0","OUTPUT","STOP"],task)
    assert not wrong.success and wrong.reward < 0


@pytest.mark.parametrize("program", [["__import__('os').system('echo bad')"], ["STOP"]*9, [None]])
def test_source_injection_and_size_are_rejected_before_execution(program):
    with pytest.raises(ValueError):
        render_python(program)
    result = PythonEvaluator().evaluate(program,curriculum_task(2))
    assert not result.success and not result.valid and result.reward < 0


def test_worker_rejects_unbounded_inputs_and_reports_stack_errors():
    for inputs in [[2**129], [True], [1.5], list(range(33))]:
        with pytest.raises(ValueError,match="invalid_inputs"):
            execute(["INPUT","OUTPUT","STOP"],inputs)
    assert execute(["OUTPUT","STOP"],[1])[0]["status"] == "stack_underflow"
    assert execute(["INPUT","OUTPUT"],[1])[0]["status"] == "missing_stop"


def test_timeout_becomes_negative_reward_without_crashing_world(monkeypatch):
    def timeout(*args,**kwargs):
        raise subprocess.TimeoutExpired("worker",3)
    monkeypatch.setattr("worlds.python_world.subprocess.run",timeout)
    result=PythonEvaluator().evaluate(["INPUT","OUTPUT","STOP"],curriculum_task(2))
    assert result.status == "timeout" and result.reward == -1 and not result.success


def test_python_world_causal_feedback_and_generation_limit():
    world=PythonCodeWorld("constant_zero")
    for token in ["CONST_0","OUTPUT","STOP"]:
        world.step(token)
    assert world.evaluation.success and world.reward()==1
    np.testing.assert_array_equal(world.observe()[-2:],[0,0])
    world.reset()
    np.testing.assert_array_equal(world.observe()[-2:],[1,1])
    for _ in range(8): world.step("INPUT")
    assert world.evaluation.status == "generation_limit" and world.reward()<0


@pytest.fixture
def live_session(tmp_path,monkeypatch):
    import flycore.live_session as module
    ids=np.arange(132)
    circuit=dict(neuron_ids=ids,source=np.arange(116),target=116+np.arange(116)%16,synapses=np.full(116,300))
    populations=dict(observation_size=29,input_populations={str(i):[2*i,2*i+1] for i in range(58)},
                     output_populations={t:[116+2*i,117+2*i] for i,t in enumerate(FlyLangVM.ACTIONS)})
    monkeypatch.setattr(module,"load_candidate",lambda folder:(circuit,populations,["acetylcholine"]*132))
    def load(*args):
        return PopulationCore(circuit,populations,["acetylcholine"]*132,signs={"acetylcholine":1},scale=1,input_current=500)
    monkeypatch.setattr(module,"load_endpoint",load)
    pilot=tmp_path/"pilot";pilot.mkdir()
    (pilot/"config.yaml").write_text(yaml.safe_dump(dict(candidate_folder="fixture",duration_ms=12)))
    for stage in (1,2):
        p=pilot/"seed-7"/"original"/f"stage-{stage}";p.mkdir(parents=True)
        (p/"endpoint.npz").write_bytes(b"immutable fixture endpoint")
    return module.LiveSession(pilot,tmp_path/"sessions")


def test_live_session_step_learns_logs_real_source_and_respects_freeze(live_session):
    session=live_session
    for _ in range(8):
        state=session.command({"action":"step"})
        if state["result"]:break
    assert state["episode"] == 1 and state["updates"] == 1
    records=(session.folder/"episodes.jsonl").read_text().splitlines()
    record=json.loads(records[0]); assert record["source"] == state["source"]
    assert record["result"] == state["result"]
    session.command({"action":"settings","learning":False})
    before=session.agent.readout.weights.copy()
    for _ in range(8):
        state=session.command({"action":"step"})
        if state["episode"] == 2:break
    np.testing.assert_array_equal(before,session.agent.readout.weights)
    assert state["updates"] == 1
    session.limit=2
    with pytest.raises(ValueError,match="sınır"):
        session.command({"action":"start"})


def test_decision_telemetry_does_not_sample_or_change_learning(live_session):
    from flycore.policy_diagnostics import decision_snapshot
    agent=live_session.agent
    agent.inject_observation(live_session.world.observe());agent.simulate(12)
    other=copy.deepcopy(agent);mask=live_session.world.action_mask()
    for _ in range(4):
        measured=decision_snapshot(agent,mask,0)
    assert measured['selected'] is None
    assert sum(measured['probabilities'])==pytest.approx(1)
    assert all(p==0 for p,allowed in zip(measured['probabilities'],mask) if not allowed)
    assert json.dumps(agent.rng.bit_generator.state)==json.dumps(other.rng.bit_generator.state)
    for _ in range(5):
        assert agent.decode_action(mask)==other.decode_action(mask)
    np.testing.assert_array_equal(agent.readout.eligibility,other.readout.eligibility)
    np.testing.assert_array_equal(agent.readout.weights,other.readout.weights)


def test_live_policy_records_pre_update_probabilities_and_restores_trace(live_session):
    from flycore.live_session import LiveSession
    session=live_session
    a=session.command({'action':'step'})
    assert a['policy']['position']==0 and a['policy']['selected']==a['token']
    saved=copy.deepcopy(a['policy'])
    restored=LiveSession(session.pilot,session.output)
    assert restored.snapshot()['policy']==saved
    assert restored.program_decisions==session.program_decisions
    for _ in range(8):
        a=session.command({'action':'step'});b=restored.command({'action':'step'})
        assert a['policy']==b['policy'] and a['program']==b['program']
        if a['result']:break
    record=json.loads((session.folder/'episodes.jsonl').read_text().splitlines()[-1])
    assert record['decisions'][0]==saved and len(record['decisions'])==len(record['program'])
    assert a['repetition']['episodes']==1 and a['repetition']['unique_programs']==1
    assert restored.snapshot()['repetition']==a['repetition']


def test_old_checkpoint_migrates_diagnostics_without_inventing_probabilities(live_session):
    from flycore.live_session import LiveSession
    from flycore.live_checkpoint import OPTIONAL_SESSION_FIELDS
    session=live_session
    for _ in range(8):
        if session.command({'action':'step'})['result']:break
    path=session.folder/'live_state.npz'
    with np.load(path,allow_pickle=False) as archive:
        arrays={k:archive[k] for k in archive.files}
    metadata=json.loads(str(arrays['metadata']))
    for key in OPTIONAL_SESSION_FIELDS:metadata['session'].pop(key)
    arrays['metadata']=np.array(json.dumps(metadata))
    with path.open('wb') as handle:np.savez_compressed(handle,**arrays)
    restored=LiveSession(session.pilot,session.output)
    assert restored.snapshot()['policy'] is None and restored.program_decisions==[]
    assert restored.snapshot()['repetition']==session.snapshot()['repetition']
    np.testing.assert_array_equal(restored.agent.readout.weights,session.agent.readout.weights)
    assert restored.agent.readout.baseline==session.agent.readout.baseline


def test_repetition_window_counts_exact_programs_and_separates_success():
    from flycore.policy_diagnostics import repetition_snapshot
    rows=[dict(program=['STOP'],status='no_output',success=False)]*10
    rows += [dict(program=['INPUT','OUTPUT','STOP'],status='ok',success=True)]*39
    rows += [dict(program=['INPUT','INPUT','ADD','OUTPUT','STOP'],status='ok',success=False)]
    measured=repetition_snapshot(rows)
    assert measured==dict(episodes=40,unique_programs=2,repeat_fraction=.95,
                          dominant_fraction=.975,empty_outputs=0,successes=39,arithmetic_commands=1)


def test_output_grammar_is_target_independent_and_does_not_inject_completion():
    from worlds.python_world import ALL_KINDS
    worlds=[PythonCodeWorld(kind,require_output=True) for kind in ALL_KINDS]
    for world in worlds:
        assert not world.action_mask()[-1]
        world.step('INPUT')
        assert world.action_mask()[6] and not world.action_mask()[-1]
        world.step('OUTPUT')
        assert world.action_mask()[-1]
    for world in worlds[1:]:np.testing.assert_array_equal(world.action_mask(),worlds[0].action_mask())
    assert PythonCodeWorld().action_mask()[-1]  # Legacy research remains unchanged.
    world=PythonCodeWorld(require_output=True)
    for _ in range(8):world.step('INPUT')
    assert world.program==['INPUT']*8 and world.evaluation.status=='generation_limit'
    assert not world.evaluation.success


def test_exploration_preserves_weights_and_survives_resume_and_task_change(live_session):
    from flycore.live_session import LiveSession
    session=live_session;before=session.agent.readout.weights.copy()
    rng=json.dumps(session.agent.rng.bit_generator.state);baseline=session.agent.readout.baseline
    session.command({'action':'settings','exploration':True})
    assert session.world.require_output and session.agent.readout.temperature==2
    np.testing.assert_array_equal(before,session.agent.readout.weights)
    assert session.agent.readout.baseline==baseline and json.dumps(session.agent.rng.bit_generator.state)==rng
    session.command({'action':'next_round','task':'arithmetic'})
    restored=LiveSession(session.pilot,session.output)
    assert restored.exploration and restored.world.require_output
    assert restored.agent.readout.temperature==2 and restored.agent.readout.entropy_bonus==.05
    for _ in range(2):
        a=session.command({'action':'step'});b=restored.command({'action':'step'})
        assert a['program']==b['program'] and a['policy']==b['policy']
    with pytest.raises(ValueError,match='Ayarları'):session.command({'action':'settings','exploration':False})
    session.command({'action':'reset'})
    assert session.world.require_output and session.agent.readout.temperature==2
    session.command({'action':'settings','exploration':False})
    assert not session.world.require_output and session.agent.readout.temperature==1


def test_versioned_examples_ignore_task_labels_and_hidden_results():
    from dataclasses import replace
    from experiments.task_signal_study import EncodedWorld
    old=PythonCodeWorld('arithmetic',seed=71,max_tokens=16,require_output=True)
    compatible=EncodedWorld('arithmetic',seed=71,max_tokens=16,require_output=True)
    relative=EncodedWorld('arithmetic',seed=71,max_tokens=16,require_output=True,encoding='relative_v2')
    assert old.task==compatible.task==relative.task
    for prefix in ([],['INPUT'],['INPUT','CONST_1']):
        old.program=prefix.copy();compatible.program=prefix.copy();relative.program=prefix.copy()
        np.testing.assert_array_equal(old.observe(),compatible.observe())
        before=relative.observe()
        relative.task=replace(relative.task,name='unrelated label',tests=((999,123),),hidden_tests=((1000,456),))
        np.testing.assert_array_equal(before,relative.observe())
        outside=np.r_[0:5,11:29]
        np.testing.assert_array_equal(old.observe()[outside],relative.observe()[outside])
        assert relative.observe().shape==(29,) and np.isfinite(relative.observe()).all()
        assert np.abs(relative.observe()).max()<=1
        np.testing.assert_array_equal(old.action_mask(),relative.action_mask())


def test_relative_examples_preserve_increment_direction_on_unseen_magnitudes():
    from worlds.example_encoding import encode_pair
    for x in (-257,-8,0,12,511):
        assert encode_pair(x,x,'relative_v2')[1]==0
        assert encode_pair(x,x+1,'relative_v2')[1]==.5
        assert encode_pair(x,x-1,'relative_v2')[1]==-.5
        assert encode_pair(x,2*x,'relative_v2')[1]==encode_pair(x,2*x,'absolute_v1')[0]
    assert encode_pair(3,None,'relative_v2')==encode_pair(3,None)
    with pytest.raises(ValueError):encode_pair(3,4,'task label')


def test_smooth_neural_features_distinguish_rates_after_hard_saturation(live_session):
    from experiments.task_signal_study import smooth_readout_activity
    agent=live_session.agent;agent.feature_scale=np.full(8,64.0)
    agent.neural_activity=np.array([0,1/64,2/64,3/64,4/64,5/64,6/64,7/64])
    original=agent.neural_activity.copy()
    assert len(set(agent.readout_activity()))==2
    smooth=smooth_readout_activity(agent)
    assert len(set(smooth))==8 and smooth[0]==0 and np.all(smooth<1)
    np.testing.assert_array_equal(agent.neural_activity,original)
    agent.zero_readout_activity=True
    np.testing.assert_array_equal(smooth_readout_activity(agent),np.zeros(8))


def test_sensory_warmup_counts_ticks_once_and_checks_numerical_state(live_session):
    from experiments.task_signal_study import warmed_simulate
    agent=live_session.agent
    agent.inject_observation(live_session.world.observe())
    warmed_simulate(agent,12)
    assert agent.simulation_steps==48 and len(agent.last_spike_trace)==12
    warmed_simulate(agent,12)
    assert agent.simulation_steps==60
    agent.reset();agent.inject_observation(live_session.world.observe())
    warmed_simulate(agent,12)
    assert agent.simulation_steps==48
    assert agent.last_finite and -200<=agent.last_voltage_min<=agent.last_voltage_max<=0


def test_task_signal_evaluation_preserves_parent_and_pairs_control_examples(live_session):
    from types import MethodType
    from experiments.task_learning_study import evaluate
    from experiments.task_signal_study import smooth_readout_activity,warmed_simulate
    agent=live_session.agent
    agent.readout_activity=MethodType(smooth_readout_activity,agent)
    agent.simulate=MethodType(warmed_simulate,agent)
    weights=agent.readout.weights.copy();trace=agent.readout.eligibility.copy()
    rng=json.dumps(agent.rng.bit_generator.state);voltage=agent.engine.voltage.copy()
    rows=[evaluate(agent,'relative_smooth_warm',7,4,intervention=mode)
          for mode in ('live','zero','wrong_examples')]
    assert all([(r['task'],r['examples']) for r in run]==[(r['task'],r['examples']) for r in rows[0]] for run in rows)
    assert set(r['task'] for r in rows[0])=={'identity','increment','decrement','double'}
    np.testing.assert_array_equal(agent.readout.weights,weights)
    np.testing.assert_array_equal(agent.readout.eligibility,trace)
    np.testing.assert_array_equal(agent.engine.voltage,voltage)
    assert json.dumps(agent.rng.bit_generator.state)==rng and agent.readout.updates==0


def test_wrong_examples_intervention_keeps_actual_reward_task():
    from experiments.task_learning_study import WrongExamplesWorld
    from experiments.task_signal_study import EncodedWorld
    actual=EncodedWorld('arithmetic',seed=19,encoding='relative_v2')
    wrong=WrongExamplesWorld('arithmetic',seed=19,encoding='relative_v2')
    assert actual.task==wrong.task
    assert not np.array_equal(actual.observe()[5:11],wrong.observe()[5:11])
    program={'identity':['INPUT','OUTPUT','STOP'],
             'increment':['INPUT','CONST_1','ADD','OUTPUT','STOP'],
             'decrement':['INPUT','CONST_1','SUB','OUTPUT','STOP'],
             'double':['INPUT','INPUT','ADD','OUTPUT','STOP']}[actual.active_task]
    for token in program:actual.step(token);wrong.step(token)
    assert actual.evaluation==wrong.evaluation and actual.evaluation.success


def test_expression_curriculum_masks_are_task_independent_and_allow_all_arithmetic():
    from worlds.expression_world import ExpressionWorld
    kinds=['identity','increment','decrement','double']
    worlds=[ExpressionWorld(kind,encoding='relative_v2',require_output=True) for kind in kinds]
    for prefix,expected in [([],['INPUT','CONST_0','CONST_1']),
                            (['INPUT'],['INPUT','CONST_0','CONST_1','OUTPUT']),
                            (['INPUT','CONST_1'],['ADD','SUB','MUL']),
                            (['INPUT','CONST_1','SUB'],['OUTPUT']),
                            (['INPUT','CONST_1','SUB','OUTPUT'],['STOP'])]:
        for world in worlds:
            world.program=prefix.copy()
            assert [t for t,allowed in zip(world.actions,world.action_mask()) if allowed]==expected
    programs=[['INPUT','OUTPUT','STOP'],['INPUT','CONST_1','ADD','OUTPUT','STOP'],
              ['INPUT','CONST_1','SUB','OUTPUT','STOP'],['INPUT','INPUT','ADD','OUTPUT','STOP']]
    for kind,program in zip(kinds,programs):
        world=ExpressionWorld(kind,encoding='relative_v2',require_output=True)
        for token in program:
            assert world.action_mask()[world.actions.index(token)]
            world.step(token)
        assert world.evaluation.success and world.reward()==1


def test_discovery_evaluation_is_read_only_and_grammar_is_not_a_task_oracle(live_session):
    from types import MethodType
    from experiments.discovery_reinforcement import evaluate,record_decode,make_world
    from experiments.task_signal_study import smooth_readout_activity,warmed_simulate
    agent=live_session.agent
    agent.simulate=MethodType(warmed_simulate,agent);agent.readout_activity=MethodType(smooth_readout_activity,agent)
    agent.decode_action=MethodType(record_decode,agent)
    before=copy.deepcopy(agent)
    for mode in ('live','zero','wrong'):
        rows=evaluate(agent,'expression_replay',7,episodes=4,mode=mode)
        assert all(3<=len(r['program'])<=5 and r['status']=='ok' for r in rows)
    np.testing.assert_array_equal(agent.readout.weights,before.readout.weights)
    np.testing.assert_array_equal(agent.engine.voltage,before.engine.voltage)
    assert json.dumps(agent.rng.bit_generator.state)==json.dumps(before.rng.bit_generator.state)
    assert agent.readout.updates==before.readout.updates
    # A permitted expression can still be wrong for the task.
    world=make_world('expression',17)
    if world.active_task=='identity':program=['CONST_0','OUTPUT','STOP']
    else:program=['INPUT','OUTPUT','STOP']
    for token in program:world.step(token)
    assert world.evaluation.executable and not world.evaluation.success


def test_controls_cannot_change_learning_mid_program_or_accept_unknown_task(live_session):
    session=live_session
    session.world.step("INPUT")
    with pytest.raises(ValueError,match="Ayarları"):
        session.command({"action":"settings","learning":False})
    with pytest.raises(ValueError,match="unknown task"):
        session.command({"action":"reset","task":"shell"})
    assert session.world.program == ["INPUT"]


def test_local_http_server_rejects_foreign_origins_and_file_traversal(live_session):
    server=ThreadingHTTPServer(("127.0.0.1",0),handler_for(live_session))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base+"/api/state") as response:
            assert json.load(response)["task"] == "identity"
        request=Request(base+"/api/control",data=b'{"action":"start"}',headers={"Content-Type":"application/json","Origin":"https://foreign.example"})
        with pytest.raises(HTTPError) as error:urlopen(request)
        assert error.value.code == 403 and not live_session.running
        with pytest.raises(HTTPError) as error:urlopen(base+"/../PROJE_DURUMU.md")
        assert error.value.code == 404
        request=Request(base+"/api/control",data=b'{"action":"step"}',headers={"Content-Type":"application/json"})
        with urlopen(request) as response:assert len(json.load(response)["program"]) == 1
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)


def test_mixed_schedule_is_balanced_reproducible_and_does_not_skip_first_task():
    schedules=[]
    for _ in range(2):
        world=PythonCodeWorld("mixed",seed=31)
        first=world.task
        rng=json.dumps(world.task_rng.bit_generator.state)
        world.observe();world.reset();world.reset()
        assert world.task==first and json.dumps(world.task_rng.bit_generator.state)==rng
        order=[]
        for i in range(9):
            order.append(world.active_task)
            np.testing.assert_array_equal(world.observe()[1:5],[0,0,1,0])
            token={"identity":"INPUT","constant_one":"CONST_1","constant_zero":"CONST_0"}[world.active_task]
            for action in [token,"OUTPUT","STOP"]:world.step(action)
            assert world.evaluation.success and world.reward()==1
            world.reset()
            np.testing.assert_array_equal(world.observe()[-2:],[1,1])
        schedules.append(order)
        for start in (0,3,6):assert set(order[start:start+3])==set(MIXED_KINDS)
    assert schedules[0]==schedules[1]


@pytest.mark.parametrize("split",["train","heldout"])
def test_mixed_examples_and_tests_are_disjoint_and_distinguish_tasks(split):
    pool,visible,hidden=map(set,MIXED_SPLITS[split])
    assert not pool&visible and not pool&hidden and not visible&hidden
    assert not pool&{0,1}
    world=PythonCodeWorld("mixed",split=split,seed=8)
    assert len(world.task.examples)==3
    assert all(y==target_for(world.active_task,x) for x,y in world.task.examples)
    assert not set(MIXED_SPLITS['train'][0])&set(MIXED_SPLITS['heldout'][0])


def test_wrong_example_control_changes_only_visible_targets_not_actual_task():
    actual=PythonCodeWorld("mixed",seed=9,split="heldout")
    wrong=WrongExamplesWorld("mixed",seed=9,split="heldout")
    assert actual.task==wrong.task and actual.active_task==wrong.active_task
    changed=np.flatnonzero(actual.observe()!=wrong.observe())
    np.testing.assert_array_equal(changed,[6,8,10])


def test_live_mixed_mode_keeps_one_model_and_reports_three_task_counters(live_session):
    session=live_session;session.command({"action":"reset","task":"mixed"})
    agent_id=id(session.agent)
    for _ in range(24):
        state=session.command({"action":"step"})
        if state["episode"]==3:break
    assert state["supports_mixed"] and state["task"]=="mixed"
    assert state["episode"]==3 and state["updates"]==3 and id(session.agent)==agent_id
    assert {state['per_task'][kind]['attempts'] for kind in MIXED_KINDS}=={1}
    records=[json.loads(line) for line in (session.folder/"episodes.jsonl").read_text().splitlines()]
    assert {row['active_task'] for row in records}==set(MIXED_KINDS)
    assert all(row['task']=='mixed' and len(row['examples'])==3 for row in records)


def test_mixed_evaluation_does_not_modify_training_weights_or_rng(live_session):
    agent=live_session.agent
    weights=agent.readout.weights.copy();rng=json.dumps(agent.rng.bit_generator.state)
    result=evaluate_mixed(agent,seed=9,episodes=3,intervention="zero")
    assert result['episodes']==3 and set(result['per_task'])==set(MIXED_KINDS)
    assert {v['episodes'] for v in result['per_task'].values()}=={1}
    np.testing.assert_array_equal(agent.readout.weights,weights)
    assert agent.readout.updates==0 and json.dumps(agent.rng.bit_generator.state)==rng


def test_spike_frames_are_measured_and_do_not_change_dynamics(live_session):
    import copy
    a=live_session.agent
    a.inject_observation(live_session.world.observe())
    b=copy.deepcopy(a); b.capture_spike_frames=False
    a.simulate(12); b.simulate(12)
    reconstructed=np.zeros(len(a.ids),dtype=int)
    for frame in a.last_spike_frames:
        assert len(frame)==len(set(frame))
        reconstructed[frame]+=1
    np.testing.assert_array_equal(reconstructed,a.last_spike_counts)
    assert [len(frame) for frame in a.last_spike_frames]==a.last_spike_trace
    np.testing.assert_array_equal(np.flatnonzero(a.engine.activity),a.last_spike_frames[-1])
    np.testing.assert_array_equal(a.engine.voltage,b.engine.voltage)
    np.testing.assert_array_equal(a.neural_activity,b.neural_activity)
    assert json.dumps(a.rng.bit_generator.state)==json.dumps(b.rng.bit_generator.state)
    assert b.last_spike_frames==[]
    a.reset()
    assert not a.last_spike_counts.any() and a.last_spike_frames==[] and a.last_spike_trace==[]


def test_brain_geometry_preserves_id_coordinates_and_real_edges(live_session,tmp_path):
    import pandas as pd
    from flycore.neural_view import brain_geometry
    path=tmp_path/'neurons.parquet'
    pd.DataFrame(dict(bodyId=[116,0,117,1,2],somaLocation=[[3,4,5],[1,2,3],None,[6,7,8],[float('nan'),1,2]],
                      type=['target','source','','other','bad'],superclass=['cb_intrinsic']*5)).to_parquet(path)
    agent=live_session.agent
    geo=brain_geometry(agent,path)
    assert geo['ids']==agent.ids.tolist() and geo['positions'][0]==[1,2,3]
    assert geo['positions'][116]==[3,4,5] and geo['types'][0]=='source'
    assert geo['positions'][117] is None and geo['positions'][2] is None
    assert geo['positioned']==3 and geo['missing_positions']==129
    assert geo['edges']==[[0,116]]
    for source,target in geo['edges']:assert agent.base_matrix[target,source]!=0
    assert geo['roles'][0]=='input' and geo['roles'][116]=='INPUT'
    missing=brain_geometry(agent,tmp_path/'absent.parquet')
    assert missing['positioned']==0 and missing['edges']==[]


def test_neural_api_is_read_only_and_clears_old_activity_on_new_session(live_session):
    session=live_session
    initial=session.snapshot()['neural']
    assert initial['sequence']==0 and initial['window_ms']==0 and not any(initial['counts'])
    state=session.command({'action':'step'})
    neural=state['neural']
    assert neural['sequence']==1 and neural['elapsed_ms']==12 and neural['window_ms']==12
    assert neural['window_spikes']==sum(neural['counts'])==sum(neural['trace'])
    assert neural['active_neurons']==np.count_nonzero(session.agent.last_spike_counts)
    np.testing.assert_array_equal(neural['voltage_mv'],np.round(session.agent.engine.voltage,2))
    rng=json.dumps(session.agent.rng.bit_generator.state)
    assert session.snapshot()['neural']==neural
    assert json.dumps(session.agent.rng.bit_generator.state)==rng
    neural['counts'][0]=999
    assert session.snapshot()['neural']['counts'][0]!=999
    reset=session.command({'action':'reset'})['neural']
    assert reset['sequence']==0 and reset['elapsed_ms']==0 and not any(reset['counts'])
    assert reset['frames']==[] and set(reset['voltage_mv'])=={-70.0}


def test_brain_geometry_http_uses_same_origin_guard(live_session):
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(live_session))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(base+'/api/brain') as response:
            geometry=json.load(response)
        assert geometry['ids']==live_session.agent.ids.tolist()
        request=Request(base+'/api/brain',headers={'Origin':'https://foreign.example'})
        with pytest.raises(HTTPError) as error:urlopen(request)
        assert error.value.code==403
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)


def test_long_python_program_and_intermediate_integer_bounds():
    program=['INPUT']+['CONST_1','ADD']*5+['OUTPUT','STOP']
    assert len(program)==13
    assert execute(program,[-2,7],16)[0]['output']==3
    result=PythonEvaluator(max_tokens=16).evaluate(program,Task(2,'plus5',(),((-2,3),(7,12)),()))
    assert result.success
    with pytest.raises(ValueError,match='program_limit'):execute(program,[1])
    overflow=['INPUT','INPUT','MUL','INPUT','MUL','CONST_0','OUTPUT','STOP']
    assert execute(overflow,[2**127],32)[0]['status']=='integer_limit'
    for budget in (True,0,9,33):
        with pytest.raises(ValueError):PythonCodeWorld(max_tokens=budget)


def test_long_world_keeps_neural_channel_mapping_and_exposes_later_positions():
    from worlds.population_world import PopulationCodeWorld
    short=PopulationCodeWorld(2,max_tokens=8)
    long=PythonCodeWorld('identity',max_tokens=32)
    for count in range(8):
        short.program=['INPUT']*count;long.program=list(short.program)
        np.testing.assert_array_equal(short.observe(),long.observe())
    long.program=['INPUT']*8
    assert long.observe().shape==(29,) and long.observe()[18]==.5
    long.program=['INPUT']*9
    assert long.observe()[18]==pytest.approx(1/3)
    world=PythonCodeWorld('constant_zero',max_tokens=16)
    for token in ['CONST_0']*10+['OUTPUT','STOP']:world.step(token)
    assert world.evaluation.success and len(world.program)==12


def test_live_round_and_task_change_preserve_learning(live_session):
    session=live_session
    for _ in range(8):
        state=session.command({'action':'step'})
        if state['result']:break
    before=session.agent.readout.weights.copy();baseline=session.agent.readout.baseline
    rng=json.dumps(session.agent.rng.bit_generator.state)
    count=state['updates'];completed=state['episode']
    session.command({'action':'settings','max_tokens':32})
    state=session.command({'action':'next_round','task':'mixed'})
    np.testing.assert_array_equal(before,session.agent.readout.weights)
    assert state['updates']==count and state['episode']==completed and state['limit']==completed+100
    assert session.agent.readout.baseline==baseline and json.dumps(session.agent.rng.bit_generator.state)==rng
    assert session.world.max_tokens==32 and state['program_limit']==32
    assert state['supports_continuation'] and (session.folder/'live_state.npz').exists()


def test_full_checkpoint_restores_mid_program_and_identical_next_decisions(live_session):
    from flycore.live_session import LiveSession
    session=live_session
    state=session.command({'action':'step'})
    assert not state['result'] and session.agent.readout.decisions>0
    old_folder=session.folder
    restored=LiveSession(session.pilot,session.output,session.seed)
    assert restored.folder!=old_folder and not restored.running
    assert restored.world.program==session.world.program
    np.testing.assert_array_equal(restored.agent.engine.voltage,session.agent.engine.voltage)
    np.testing.assert_array_equal(restored.agent.readout.eligibility,session.agent.readout.eligibility)
    assert json.dumps(restored.world.task_rng.bit_generator.state)==json.dumps(session.world.task_rng.bit_generator.state)
    for _ in range(8):
        a=session.command({'action':'step'});b=restored.command({'action':'step'})
        assert a['program']==b['program'] and a['result']==b['result']
        np.testing.assert_array_equal(session.agent.readout.weights,restored.agent.readout.weights)
        np.testing.assert_array_equal(session.agent.engine.voltage,restored.agent.engine.voltage)
        if a['result']:break
    assert session.agent.readout.updates==restored.agent.readout.updates==1
    again=LiveSession(restored.pilot,restored.output,restored.seed)
    assert again.agent.readout.baseline==restored.agent.readout.baseline
    assert again.snapshot()['result']==restored.snapshot()['result']


def test_checkpoint_corruption_or_wrong_graph_does_not_silently_reset(live_session):
    from flycore.live_session import LiveSession
    from flycore.live_checkpoint import latest_path
    path=latest_path(live_session.output)
    with np.load(path,allow_pickle=False) as stored:
        data={key:stored[key] for key in stored.files}
    meta=json.loads(str(data['metadata']));meta['signature']='wrong graph'
    data['metadata']=np.array(json.dumps(meta))
    with path.open('wb') as handle:np.savez_compressed(handle,**data)
    with pytest.raises(ValueError,match='mismatch'):LiveSession(live_session.pilot,live_session.output)
    assert latest_path(live_session.output)==path.resolve()
    (live_session.output/'latest-session.json').write_text(json.dumps(dict(folder='../escape')))
    with pytest.raises(ValueError):latest_path(live_session.output)


def test_old_endpoint_import_keeps_learned_weights_baseline_rng(live_session):
    from flycore.live_session import LiveSession
    for _ in range(8):
        state=live_session.command({'action':'step'})
        if state['result']:break
    (live_session.output/'latest-session.json').unlink()
    restored=LiveSession(live_session.pilot,live_session.output)
    np.testing.assert_array_equal(restored.agent.readout.weights,live_session.agent.readout.weights)
    assert restored.agent.readout.updates==live_session.agent.readout.updates==1
    assert restored.agent.readout.baseline==live_session.agent.readout.baseline
    assert json.dumps(restored.agent.rng.bit_generator.state)==json.dumps(live_session.agent.rng.bit_generator.state)
    assert restored.episode==live_session.episode and restored.world.program==[]


def test_checkpoint_save_failure_keeps_last_readable_archive(live_session,monkeypatch):
    from flycore.live_checkpoint import save_live,latest_path
    path=latest_path(live_session.output);original=path.read_bytes()
    def fail(*args,**kwargs):raise OSError('disk failure')
    monkeypatch.setattr(np,'savez_compressed',fail)
    with pytest.raises(OSError,match='disk failure'):save_live(live_session)
    assert path.read_bytes()==original
    assert not list(live_session.folder.glob('*.tmp'))


@pytest.mark.parametrize('kind,program',[
    ('increment',['INPUT','CONST_1','ADD','OUTPUT','STOP']),
    ('decrement',['INPUT','CONST_1','SUB','OUTPUT','STOP']),
    ('double',['INPUT','INPUT','ADD','OUTPUT','STOP']),
])
def test_new_arithmetic_tasks_match_real_python_and_hidden_cases(kind,program):
    for split in ('train','heldout'):
        world=PythonCodeWorld(kind,split=split,max_tokens=16,seed=11)
        assert world.active_task==kind and world.task.stage==2
        for x,y in world.task.examples:assert y==target_for(kind,x)
        for token in program:world.step(token)
        assert world.evaluation.success and world.reward()==1
        assert world.evaluator.evaluate(program,world.task,hidden=True).success
        sets=[{x for x,_ in values} for values in (world.task.examples,world.task.tests,world.task.hidden_tests)]
        assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]


def test_arithmetic_schedule_is_balanced_shared_cue_and_shared_examples():
    from worlds.python_world import ARITHMETIC_KINDS
    worlds=[PythonCodeWorld('arithmetic',seed=17) for _ in range(2)]
    schedules=[]
    for world in worlds:
        rows=[]
        first=world.task;world.reset();world.reset();assert world.task==first
        for _ in range(8):
            rows.append((world.active_task,[x for x,_ in world.task.examples]))
            np.testing.assert_array_equal(world.observe()[1:5],[0,0,1,0])
            world.step('STOP');world.reset()
        for start in (0,4):
            assert {r[0] for r in rows[start:start+4]}==set(ARITHMETIC_KINDS)
            assert all(r[1]==rows[start][1] for r in rows[start:start+4])
        schedules.append(rows)
    assert schedules[0]==schedules[1]
    training_inputs=set().union(*map(set,MIXED_SPLITS['train']))
    heldout=PythonCodeWorld('arithmetic',seed=17,split='heldout')
    assert not training_inputs & {x for values in (heldout.task.examples,heldout.task.tests,heldout.task.hidden_tests) for x,_ in values}


def test_old_checkpoint_gets_new_counters_without_resetting_weights(live_session):
    from flycore.live_checkpoint import save_live
    from flycore.live_session import LiveSession
    from worlds.python_world import ALL_KINDS
    live_session.per_task={k:dict(attempts=0,successes=0) for k in MIXED_KINDS}
    save_live(live_session)
    restored=LiveSession(live_session.pilot,live_session.output)
    assert set(restored.per_task)==set(ALL_KINDS)
    np.testing.assert_array_equal(restored.agent.readout.weights,live_session.agent.readout.weights)
    restored.command({'action':'next_round','task':'arithmetic'})
    for _ in range(32):
        state=restored.command({'action':'step'})
        if state['episode']==4:break
    assert state['supports_arithmetic'] and state['episode']==4
    assert all(state['per_task'][kind]['attempts']==1 for kind in state['task_kinds'])
    again=LiveSession(restored.pilot,restored.output)
    assert again.world.task==restored.world.task
    assert again.world._pending_kinds==restored.world._pending_kinds
    assert again.per_task==restored.per_task


def test_arithmetic_evaluation_pairs_inputs_and_leaves_parent_unchanged(live_session):
    from experiments.train_arithmetic_python import evaluate
    agent=live_session.agent
    weights=agent.readout.weights.copy();rng=json.dumps(agent.rng.bit_generator.state)
    before=evaluate(agent,seed=5,episodes=4)
    zero=evaluate(agent,seed=5,episodes=4,zero=True)
    assert [(r['task'],r['examples']) for r in before['rows']]==[(r['task'],r['examples']) for r in zero['rows']]
    assert all(s['attempts']==1 for s in before['per_task'].values())
    np.testing.assert_array_equal(agent.readout.weights,weights)
    assert agent.readout.updates==0 and json.dumps(agent.rng.bit_generator.state)==rng


@pytest.mark.parametrize('error',[BrokenPipeError,ConnectionAbortedError])
def test_closed_http_client_does_not_turn_successful_command_into_engine_failure(live_session,error):
    import io
    Handler=handler_for(live_session)
    handler=Handler.__new__(Handler)
    handler.allowed=lambda:True
    payload=b'{"action":"start"}'
    handler.path='/api/control';handler.headers={'Content-Length':str(len(payload)),'Content-Type':'application/json'}
    handler.rfile=io.BytesIO(payload)
    handler.send_response=lambda *args:None
    handler.send_header=lambda *args:None
    handler.end_headers=lambda:None
    class ClosedStream:
        def write(self,data):raise error('client disconnected')
    handler.wfile=ClosedStream()
    handler.do_POST()
    assert live_session.running and live_session.error is None and live_session.phase=='ready'


def test_checkpoint_replace_retries_transient_windows_lock_without_deleting_old_file(tmp_path,monkeypatch):
    from pathlib import Path
    from flycore.live_checkpoint import atomic_json
    path=tmp_path/'pointer.json';path.write_text('{"old":true}')
    replace=Path.replace;calls=[]
    def locked(source,target):
        calls.append(source)
        if len(calls)<=2:
            assert path.read_text()=='{"old":true}'
            error=PermissionError('temporary sharing lock');error.winerror=32;raise error
        return replace(source,target)
    monkeypatch.setattr(Path,'replace',locked)
    monkeypatch.setattr('flycore.live_checkpoint.time.sleep',lambda delay:None)
    atomic_json(path,dict(new=True))
    assert len(calls)==3 and json.loads(path.read_text())=={'new':True}
    def permanent(source,target):
        error=PermissionError('persistent lock');error.winerror=5;raise error
    monkeypatch.setattr(Path,'replace',permanent)
    with pytest.raises(PermissionError):atomic_json(path,dict(replacement=True))
    assert json.loads(path.read_text())=={'new':True} and not list(tmp_path.glob('*.tmp'))


def test_window_learning_evaluation_measures_real_ticks_and_preserves_parent(live_session):
    from types import MethodType
    from experiments.task_signal_study import smooth_readout_activity,warmed_simulate
    from experiments.window_learning_study import evaluate
    agent=live_session.agent
    agent.simulate=MethodType(warmed_simulate,agent)
    agent.readout_activity=MethodType(smooth_readout_activity,agent)
    weights=agent.readout.weights.copy();voltage=agent.engine.voltage.copy()
    rng=json.dumps(agent.rng.bit_generator.state)
    short=evaluate(agent,12,7,episodes=4)
    long=evaluate(agent,36,7,episodes=4)
    wrong=evaluate(agent,36,7,episodes=4,mode='wrong')
    assert [(r['task'],r['examples']) for r in short]==[(r['task'],r['examples']) for r in long]==[(r['task'],r['examples']) for r in wrong]
    for window,rows in ((12,short),(36,long),(36,wrong)):
        assert all(r['simulation_steps']==36+window*len(r['program']) for r in rows)
        assert all(r['metrics']=={} and r['hidden_success'] is not None for r in rows)
    np.testing.assert_array_equal(agent.readout.weights,weights)
    np.testing.assert_array_equal(agent.engine.voltage,voltage)
    assert agent.readout.updates==0 and agent.episodes_completed==0
    assert json.dumps(agent.rng.bit_generator.state)==rng


def test_role_router_resets_positions_and_evaluation_preserves_parent(live_session):
    from flycore.role_readout import attach_role_readout
    from flycore.training import run_episode
    from experiments.discovery_reinforcement import make_world
    from experiments.window_learning_study import evaluate
    agent=copy.deepcopy(live_session.agent);attach_role_readout(agent)
    world=make_world('expression',2000007)
    initial=agent.readout.updates
    result=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=12)
    assert [s['position'] for s in agent.role_trace]==list(range(len(result.actions)))
    assert agent.role_position==len(result.actions) and agent.readout.updates==initial+1
    for state in agent.role_trace:
        if state['position']==0:assert not any(state['features'][9:]) and state['features'][8]==1
        else:assert not any(state['features'][:9]) and state['features'][17]==1
    trace=copy.deepcopy(agent.role_trace);weights=agent.readout.weights.copy();rng=json.dumps(agent.rng.bit_generator.state)
    rows=evaluate(agent,12,7,episodes=4)
    assert all(r['metrics']=={} for r in rows)
    assert agent.role_trace==trace and agent.readout.updates==initial+1
    np.testing.assert_array_equal(weights,agent.readout.weights)
    assert json.dumps(agent.rng.bit_generator.state)==rng
    agent.reset();assert agent.role_position==0 and agent.role_trace==[]


def test_distance_reward_reaches_learning_and_previous_feedback_without_hidden_mutation(live_session):
    from types import MethodType
    from flycore.training import run_episode
    from worlds.distance_reward import DistancePythonEvaluator
    from experiments.discovery_reinforcement import make_world
    from experiments.task_signal_study import smooth_readout_activity,warmed_simulate
    agent=copy.deepcopy(live_session.agent)
    agent.simulate=MethodType(warmed_simulate,agent);agent.readout_activity=MethodType(smooth_readout_activity,agent)
    world=make_world('expression',2000007);world.evaluator=DistancePythonEvaluator(max_tokens=16)
    baseline=agent.readout.baseline;updates=agent.readout.updates
    result=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=12)
    assert result.reward==world.evaluation.reward
    assert agent.last_learning_metrics['advantage']==pytest.approx(result.reward-baseline)
    assert agent.readout.updates==updates+1
    visible=world.evaluation
    world.evaluator.evaluate(world.program,world.task,hidden=True)
    assert world.evaluation is visible
    world.reset()
    assert world.observe()[-1]==result.reward and world.previous_reward==result.reward
    assert live_session.agent.readout.updates==0


def test_selection_endpoint_restore_and_parent_readonly_evaluation(live_session,tmp_path):
    from experiments.selection_evaluation_study import restore_research_endpoint,evaluate_selection
    source=live_session.agent
    endpoint=copy.deepcopy(source)
    endpoint.readout.weights[:]=np.random.default_rng(19).normal(size=(8,9))
    endpoint.readout.baseline=.4;endpoint.readout.updates=7;endpoint.episodes_completed=11
    path=tmp_path/'research.npz';endpoint.save_checkpoint(path)
    restored=restore_research_endpoint(source,path)
    np.testing.assert_array_equal(restored.readout.weights,endpoint.readout.weights)
    assert restored.readout.baseline==.4 and restored.readout.updates==7 and restored.episodes_completed==11
    weights=restored.readout.weights.copy();rng=json.dumps(restored.rng.bit_generator.state)
    voltage=restored.engine.voltage.copy();matrix=restored.base_matrix.data.copy()
    first=evaluate_selection(restored,7,'greedy',episodes=4)
    second=evaluate_selection(restored,7,'greedy',episodes=4)
    assert first==second and all(r['metrics']=={} for r in first)
    evaluate_selection(restored,7,'cool','zero',episodes=4)
    np.testing.assert_array_equal(weights,restored.readout.weights)
    np.testing.assert_array_equal(voltage,restored.engine.voltage)
    np.testing.assert_array_equal(matrix,restored.base_matrix.data)
    assert rng==json.dumps(restored.rng.bit_generator.state)
    assert restored.readout.updates==7 and restored.readout.baseline==.4 and restored.readout.temperature==2
    assert restored.episodes_completed==11 and source.readout.updates==0
    wrong=copy.deepcopy(source);wrong.base_matrix.data[0]+=1
    with pytest.raises(AssertionError):restore_research_endpoint(wrong,path)
    with pytest.raises(ValueError):evaluate_selection(restored,7,episodes=3)


def test_window_learning_counts_training_and_hidden_outcomes_separately():
    from experiments.window_learning_study import summary,episode_rows
    rows=[dict(task='identity',success=True,hidden_success=None),
          dict(task='identity',success=True,hidden_success=False)]
    assert summary(rows)['identity']==dict(attempts=2,successes=1)
    for window in (0,24,True):
        with pytest.raises(ValueError):episode_rows(None,window,7,4)
    with pytest.raises(ValueError):episode_rows(None,12,7,3)
    with pytest.raises(ValueError):episode_rows(None,12,7,4,learn=True,mode='wrong')


def test_neural_history_adapter_resets_per_program_and_preserves_evaluation_parent(live_session):
    from flycore.neural_history import attach_history
    from experiments.window_learning_study import evaluate
    agent=live_session.agent
    attach_history(agent)
    agent.inject_observation(live_session.world.observe());agent.simulate(12)
    assert agent.neural_history.steps==1
    np.testing.assert_allclose(agent.readout_activity()[16:],agent.readout_activity()[:8])
    state=copy.deepcopy(agent.neural_history)
    weights=agent.readout.weights.copy();rng=json.dumps(agent.rng.bit_generator.state)
    rows=evaluate(agent,12,7,episodes=4)
    assert all(r['simulation_steps']==36+12*len(r['program']) for r in rows)
    np.testing.assert_array_equal(agent.neural_history.first,state.first)
    np.testing.assert_array_equal(agent.readout.weights,weights)
    assert agent.neural_history.steps==1 and json.dumps(agent.rng.bit_generator.state)==rng
    agent.zero_readout_activity=True
    assert not agent.readout_activity().any()
    agent.zero_readout_activity=False;agent.disable_history=True
    assert not agent.readout_activity()[8:].any()
    agent.reset()
    assert agent.neural_history.steps==0 and not agent.readout_activity().any()


def test_history_research_endpoint_restores_weights_and_rejects_different_graph(live_session,tmp_path):
    from flycore.neural_history import attach_history
    from experiments.recover_history_evaluation import restore_endpoint
    source=live_session.agent
    candidate=copy.deepcopy(source);attach_history(candidate)
    candidate.readout.weights[:]=np.random.default_rng(9).normal(size=(8,25))
    candidate.readout.baseline=.4;candidate.readout.updates=7;candidate.episodes_completed=11
    folder=tmp_path/'endpoint';folder.mkdir()
    candidate.save_checkpoint(folder/'endpoint.npz')
    restored=restore_endpoint(source,folder,'history')
    np.testing.assert_array_equal(restored.readout.weights,candidate.readout.weights)
    assert restored.readout.baseline==.4 and restored.readout.updates==7
    assert restored.episodes_completed==11 and restored.neural_history.steps==0
    assert source.readout.weights.shape==(8,9) and source.readout.updates==0
    wrong=copy.deepcopy(source);wrong.base_matrix.data[0]+=1
    with pytest.raises(AssertionError):restore_endpoint(wrong,folder,'history')


def test_interaction_adapter_preserves_initial_policy_and_controls_only_intended_channels(live_session):
    from flycore.neural_interactions import attach_interactions
    from experiments.window_learning_study import evaluate
    source=live_session.agent
    source.readout.weights[:]=np.random.default_rng(13).normal(size=(8,9))
    source.readout.baseline=.3;source.readout.updates=200
    candidate=copy.deepcopy(source);attach_interactions(candidate)
    candidate.inject_observation(live_session.world.observe());candidate.simulate(12)
    features=candidate.readout_activity()
    _,before=source.readout.distribution(features[:8])
    _,after=candidate.readout.distribution(features)
    np.testing.assert_allclose(before,after,rtol=0,atol=1e-15)
    assert candidate.readout.weights.shape==(8,89) and not candidate.readout.weights[:,8:88].any()
    assert candidate.readout.baseline==.3 and candidate.readout.updates==200
    candidate.disable_interactions=True
    np.testing.assert_array_equal(candidate.readout_activity()[:24],features[:24])
    assert not candidate.readout_activity()[24:].any()
    candidate.disable_interactions=False;candidate.zero_readout_activity=True
    assert not candidate.readout_activity().any()
    candidate.zero_readout_activity=False
    snapshot=candidate.readout.weights.copy()
    rows=evaluate(candidate,12,7,episodes=4)
    assert all(r['simulation_steps']==36+12*len(r['program']) for r in rows)
    np.testing.assert_array_equal(candidate.readout.weights,snapshot)
    assert candidate.neural_history.steps==1 and candidate.readout.updates==200


def test_task_critic_training_and_readonly_evaluation(live_session):
    from types import MethodType
    from flycore.task_reward_reference import TaskRewardReference
    from flycore.training import run_episode
    from worlds.python_world import ARITHMETIC_KINDS
    from experiments.discovery_reinforcement import make_world
    from experiments.task_critic_study import finish_with_task_reference
    from experiments.task_signal_study import smooth_readout_activity,warmed_simulate
    from experiments.window_learning_study import evaluate
    agent=copy.deepcopy(live_session.agent)
    world=make_world('expression',2000007)
    agent.reward_reference=TaskRewardReference(ARITHMETIC_KINDS,agent.readout.baseline)
    agent.critic_world=world
    agent.finish_episode=MethodType(finish_with_task_reference,agent)
    agent.simulate=MethodType(warmed_simulate,agent)
    agent.readout_activity=MethodType(smooth_readout_activity,agent)
    initial=agent.readout.updates
    for _ in range(4):
        result=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=12)
        assert agent.last_learning_metrics['critic_task']==world.active_task
        assert agent.last_learning_metrics['advantage']==pytest.approx(
            result.reward-agent.last_learning_metrics['critic_baseline_before'])
    assert set(agent.reward_reference.counts.values())=={1} and agent.readout.updates==initial+4
    state=agent.reward_reference.state();weights=agent.readout.weights.copy()
    rng=json.dumps(agent.rng.bit_generator.state)
    rows=evaluate(agent,12,7,episodes=4)
    assert all(r['metrics']=={} for r in rows)
    assert agent.reward_reference.state()==state and agent.readout.updates==initial+4
    np.testing.assert_array_equal(agent.readout.weights,weights)
    assert json.dumps(agent.rng.bit_generator.state)==rng
