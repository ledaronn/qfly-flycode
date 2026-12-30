"""Audit old own-action updates and fixed-suffix, same-shape substitutions."""

import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.decision_credit import decision_credit
from flycore.live_checkpoint import restore_live
from flycore.live_session import LiveSession
from flycore.self_imitation import reinforce_success
from worlds.python_worker import ACTIONS,execute
from worlds.python_world import MIXED_SPLITS,target_for


def program_reward(program,task):
    """Training cases only; same scoring formula as PythonEvaluator."""
    inputs=list(MIXED_SPLITS['train'][1]);results=execute(program,inputs,16)
    valid=all(r['status'] in ('ok','no_output') for r in results)
    passed=sum(r['status']=='ok' and r['output']==target_for(task,x) for r,x in zip(results,inputs))
    return 1. if passed==len(inputs) else -.75 if not valid else -.1-.4*(1-passed/len(inputs))


def substitution_credit(readout,trace,program,task):
    """Operand/operator families preserve grammar/stack shape, suffix fixed.

    This excludes OUTPUT/STOP and structure changes. Neural states after a
    changed token are NOT re-simulated; this is a local program intervention,
    not an on-policy Q estimate or a training signal.
    """
    if len(trace)!=len(program) or any(ACTIONS[s['action']]!=t for s,t in zip(trace,program)):
        raise ValueError('program must match recorded actions')
    base=program_reward(program,task);rows=[]
    for i,(state,token) in enumerate(zip(trace,program)):
        family=('INPUT','CONST_0','CONST_1') if token in ('INPUT','CONST_0','CONST_1') else (
            ('ADD','SUB','MUL') if token in ('ADD','SUB','MUL') else ())
        alternatives=[t for t in family if state['mask'][ACTIONS.index(t)]]
        if len(alternatives)<2:continue
        _,p=readout.distribution(state['activity'],np.asarray(state['mask'],dtype=bool))
        rewards={}
        for alternative in alternatives:
            changed=list(program);changed[i]=alternative
            rewards[alternative]=program_reward(changed,task)
        mass=sum(p[ACTIONS.index(t)] for t in alternatives)
        weighted=sum(p[ACTIONS.index(t)]*r for t,r in rewards.items())/mass
        rows.append(dict(position=i,token=token,rewards=rewards,family_probability=float(mass),
                         local_difference=float(base-weighted),
                         better_alternative=any(r>base+1e-12 for r in rewards.values()),
                         worse_alternative=any(r<base-1e-12 for r in rewards.values())))
    return base,rows


def main():
    root=Path('data/runs/discovery-reinforcement')
    original=json.loads((root/'report.json').read_text(encoding='utf-8'))
    output=Path('data/runs/decision-credit-study');output.mkdir(parents=True,exist_ok=False)
    source=root/'source_live_state.npz'
    assert sha256_file(source)==original['protocol']['source_sha256']
    code=[__file__,'flycore/decision_credit.py','flycore/reward_diagnostics.py','flycore/readout.py',
          'flycore/self_imitation.py','worlds/python_worker.py','worlds/python_world.py']
    provenance=dict(code={str(p):sha256_file(p) for p in code},inputs={str(source):sha256_file(source)},
                    labels='Task identity and training targets used only in posthoc external diagnostics',
                    semantics='Expression variants only; same operand/operator family, fixed remaining program',
                    new_training_episodes=0,automatic_promotion=False)
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,source)
    runs=[]
    for run in original['runs']:
        seed,variant=run['seed'],run['variant'];folder=root/f'seed-{seed}'/variant
        for name in ('training.jsonl','replay.json','endpoint.npz'):
            provenance['inputs'][str(folder/name)]=sha256_file(folder/name)
        rows=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
        replays={}
        for replay in json.loads((folder/'replay.json').read_text(encoding='utf-8')):
            replays.setdefault(replay['at_episode'],[]).append(replay)
        policy=copy.deepcopy(session.agent.readout)
        policy.temperature=2;policy.entropy_bonus=.05;policy.warmup_updates=0
        measured=[]
        for row in rows:
            before=policy
            policy,effect=decision_credit(before,row['trace'],row['reward'])
            np.testing.assert_allclose(sum(np.log(d['probability_before']) for d in effect['decisions']),
                                       row['logp_before_reward'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(sum(np.log(d['probability_after']) for d in effect['decisions']),
                                       row['logp_after_reward'],rtol=0,atol=1e-10)
            semantic=[]
            if variant!='free':
                base,semantic=substitution_credit(before,row['trace'],row['program'],row['task'])
                np.testing.assert_allclose(base,row['reward'],rtol=0,atol=1e-12)
            measured.append(dict(episode=row['episode'],task=row['task'],success=row['success'],
                                 reward=row['reward'],program=row['program'],substitutions=semantic,**effect))
            for replay in replays.get(row['episode'],[]):
                own=rows[replay['source_episode']-1]
                assert own['success'] and own['task']==replay['task']
                metrics=reinforce_success(policy,own['trace'],learning_rate=.2,max_step_norm=.1)
                np.testing.assert_allclose(metrics['after_log_probability'],replay['after_log_probability'],rtol=0,atol=1e-10)
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            difference=float(np.max(np.abs(policy.weights-archive['readout'])))
            np.testing.assert_allclose(policy.weights,archive['readout'],rtol=0,atol=1e-10)
            metadata=json.loads(str(archive['metadata']))
            assert policy.updates==metadata['updates']
            np.testing.assert_allclose(policy.baseline,metadata['baseline'],rtol=0,atol=1e-12)
        (output/f'seed-{seed}-{variant}.json').write_text(json.dumps(measured,allow_nan=False),encoding='utf-8')
        runs.append(dict(seed=seed,variant=variant,episodes=len(rows),endpoint_max_difference=difference,
                         replay_steps=sum(map(len,replays.values()))))
        print(json.dumps(runs[-1]),flush=True)
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (output/'report.json').write_text(json.dumps(dict(status='reproduced',runs=runs,
         new_training_episodes=0,automatic_promotion=False),indent=2),encoding='utf-8')


if __name__=='__main__':main()
