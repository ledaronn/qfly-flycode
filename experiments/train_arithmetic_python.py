"""Small, paired arithmetic study from a COPY of the user's learned live model."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from flycore.training import run_episode
from worlds.python_world import PythonCodeWorld, ARITHMETIC_KINDS
from .train_mixed_python import checked_simulate


def evaluate(agent, *, seed, episodes=32, duration_ms=12, zero=False):
    if type(episodes) is not int or episodes<=0 or episodes%4:
        raise ValueError('evaluation requires complete four-task blocks')
    candidate=copy.deepcopy(agent)
    candidate.rng=np.random.default_rng(seed+8000000)
    candidate.zero_readout_activity=zero
    world=PythonCodeWorld('arithmetic',split='heldout',seed=seed+9000000,max_tokens=16)
    initial=candidate.readout.weights.copy();updates=candidate.readout.updates
    rows=[]
    for _ in range(episodes):
        result=run_episode(candidate,world,learn=False,mask_actions=True,max_actions=16,duration_ms=duration_ms)
        visible=world.evaluation
        hidden=world.evaluator.evaluate(world.program,world.task,hidden=True)
        rows.append(dict(task=world.active_task,program=list(result.actions),examples=world.task.examples,
                         success=visible.success,hidden_success=hidden.success,valid=visible.valid,
                         hidden_accuracy=hidden.pass_fraction,status=visible.status,hidden_status=hidden.status,
                         reward=visible.reward,source=world.source))
    if not np.array_equal(initial,candidate.readout.weights) or candidate.readout.updates!=updates:
        raise RuntimeError('evaluation changed weights')
    return dict(episodes=episodes,zero=zero,per_task={kind:dict(
        attempts=sum(r['task']==kind for r in rows),
        successes=sum(r['task']==kind and r['success'] for r in rows),
        hidden_successes=sum(r['task']==kind and r['hidden_success'] for r in rows),
        timeouts=sum(r['task']==kind and (r['status']=='timeout' or r['hidden_status']=='timeout') for r in rows))
        for kind in ARITHMETIC_KINDS},rows=rows)


def run_study(source, output, *, pilot='data/runs/readout-dependence/scaled_bias', episodes=80):
    if type(episodes) is not int or not 4<=episodes<=80 or episodes%4:
        raise ValueError('training budget must be 4..80, divisible by four')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    contents=Path(source).read_bytes()
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(contents)
    protocol=dict(source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),
                  seeds=[7,11,23],training_per_seed=episodes,evaluation_per_condition=32,
                  tasks=ARITHMETIC_KINDS,max_tokens=16,shared_stage_cue=2,
                  controls=['before','after','after_zero'],automatic_promotion=False,
                  note='Exploratory paired study. Existing signed reward; no shaping or target-program injection.')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources=[__file__,'worlds/python_world.py','worlds/python_worker.py','flycore/population.py','flycore/readout.py']
    (output/'source_hashes.json').write_text(json.dumps({s:sha256_file(s) for s in sources},indent=2),encoding='utf-8')
    template=LiveSession(pilot,output/'bootstrap',resume=False)
    restore_live(template,snapshot)
    summaries=[]
    for seed in protocol['seeds']:
        folder=output/f'seed-{seed}';folder.mkdir()
        agent=copy.deepcopy(template.agent)
        agent.capture_spike_frames=False
        agent.rng=np.random.default_rng(seed+1000000)
        agent.simulate=MethodType(checked_simulate,agent)
        duration=template.config['duration_ms']
        before=evaluate(agent,seed=seed,duration_ms=duration)
        (folder/'before.json').write_text(json.dumps(before,indent=2),encoding='utf-8')
        print(f'seed={seed} before complete',flush=True)
        initial_updates=agent.readout.updates
        agent.learning_enabled=True
        world=PythonCodeWorld('arithmetic',seed=seed+2000000,max_tokens=16)
        with (folder/'training.jsonl').open('w',encoding='utf-8') as handle:
            for i in range(episodes):
                episode=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=duration)
                handle.write(json.dumps(dict(episode=i+1,task=world.active_task,program=list(episode.actions),
                                             reward=episode.reward,status=world.evaluation.status,
                                             success=world.evaluation.success),allow_nan=False)+'\n')
                handle.flush()
        assert agent.readout.updates-initial_updates==episodes
        agent.save_checkpoint(folder/'endpoint.npz')
        result=dict(seed=seed,training_episodes=episodes,initial_updates=initial_updates,updates=agent.readout.updates,
                    before=before['per_task'])
        for name,zero in [('after',False),('after_zero',True)]:
            measured=evaluate(agent,seed=seed,duration_ms=duration,zero=zero)
            (folder/(name+'.json')).write_text(json.dumps(measured,indent=2),encoding='utf-8')
            result[name]=measured['per_task']
        summaries.append(result)
        print(f'seed={seed} completed: {result}',flush=True)
    report=dict(status='completed',protocol=protocol,runs=summaries,automatic_promotion=False)
    assert sha256_file(snapshot)==protocol['source_sha256']
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('data/runs/arithmetic-python-pilot'))
    parser.add_argument('--episodes',type=int,default=80)
    args=parser.parse_args()
    source=args.source or latest_path('data/runs/live-python')
    if source is None:raise ValueError('a learned live checkpoint is required')
    run_study(source,args.output,episodes=args.episodes)
