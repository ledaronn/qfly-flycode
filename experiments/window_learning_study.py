"""Paired reward-learning test of 12 vs 36 ms neural decision windows."""

import argparse
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from flycore.training import run_episode
from .discovery_reinforcement import make_world
from .task_signal_study import smooth_readout_activity, warmed_simulate


def summary(rows):
    from worlds.python_world import ARITHMETIC_KINDS
    return {kind:dict(attempts=sum(r['task']==kind for r in rows),
                      successes=sum(r['task']==kind and bool(r['success'] if r['hidden_success'] is None
                                                            else r['hidden_success']) for r in rows))
            for kind in ARITHMETIC_KINDS}


def episode_rows(agent, window, seed, episodes, *, learn=False, mode='live', handle=None):
    if type(window) is not int or window not in (12,36):
        raise ValueError('predefined 12 or 36 ms window required')
    if type(episodes) is not int or episodes<=0 or episodes%4:
        raise ValueError('positive balanced four-task budget required')
    if mode not in ('live','zero','wrong') or (learn and mode!='live'):
        raise ValueError('controls are evaluation only')
    world = make_world('expression',seed,'train' if learn else 'heldout',mode=='wrong')
    agent.zero_readout_activity = mode=='zero'
    rows = []
    for episode in range(1,episodes+1):
        result = run_episode(agent,world,learn=learn,mask_actions=True,max_actions=16,duration_ms=window)
        hidden = None if learn else world.evaluator.evaluate(world.program,world.task,hidden=True)
        row = dict(episode=episode,task=world.active_task,examples=world.task.examples,
                   program=list(result.actions),source=world.source,success=world.evaluation.success,
                   reward=result.reward,status=world.evaluation.status,
                   simulation_steps=result.simulation_steps,spikes=result.spikes,
                   metrics=copy.deepcopy(agent.last_learning_metrics) if learn else {},
                   hidden_success=None if hidden is None else hidden.success,
                   hidden_status=None if hidden is None else hidden.status)
        rows.append(row)
        if handle:
            handle.write(json.dumps(row,allow_nan=False)+'\n')
            handle.flush()
        if learn and episode%32==0:
            print(f'window={window} seed={seed} episode={episode}',flush=True)
    return rows


def evaluate(agent, window, seed, *, episodes=48, mode='live'):
    candidate = copy.deepcopy(agent)
    candidate.rng = np.random.default_rng(seed+8000000)
    weights, updates = candidate.readout.weights.copy(), candidate.readout.updates
    rows = episode_rows(candidate,window,seed+9000000,episodes,mode=mode)
    np.testing.assert_array_equal(weights,candidate.readout.weights)
    assert updates==candidate.readout.updates
    return rows


def run(source, output, episodes=128):
    if type(episodes) is not int or not 4<=episodes<=128 or episodes%4:
        raise ValueError('balanced training budget 4..128 required')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    snapshot = output/'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())
    protocol = dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],
                    windows_ms=[12,36],training_per_seed=episodes,before_episodes=16,
                    after_episodes=48,control_episodes=48,first_settling_ms=36,
                    shared_signal='relative_v2 + smooth 8 output rates',max_tokens=16,
                    syntax='Task-independent single-expression curriculum; forced OUTPUT/STOP',
                    temperature=2,entropy_bonus=.05,self_imitation=False,
                    gate='Each new task >=25% heldout; 36 ms beats 12 ms on new tasks; '
                         'new-task after rate > own before rate; live beats paired zero/wrong; '
                         'identity retained vs 12 ms; no timeouts.',
                    note='Same programs budget, different neural compute/time budgets. '
                         'No task labels or correct programs in the actor; hidden tests evaluation only.',
                    automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources = [__file__,'experiments/discovery_reinforcement.py','experiments/task_signal_study.py',
               'worlds/expression_world.py','worlds/example_world.py','flycore/readout.py','flycore/training.py']
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2),encoding='utf-8')
    session = LiveSession(output=output/'bootstrap',resume=False)
    restore_live(session,snapshot)
    runs = []
    for seed in protocol['seeds']:
        for window in protocol['windows_ms']:
            folder = output/f'seed-{seed}'/f'window-{window}'
            folder.mkdir(parents=True)
            agent = copy.deepcopy(session.agent)
            agent.capture_spike_frames = False
            agent.learning_enabled = True
            agent.rng = np.random.default_rng(seed+1000000)
            agent.readout.temperature = 2
            agent.readout.entropy_bonus = .05
            agent.readout.warmup_updates = 0
            agent.simulate = MethodType(warmed_simulate,agent)
            agent.readout_activity = MethodType(smooth_readout_activity,agent)
            initial_updates = agent.readout.updates
            before = evaluate(agent,window,seed,episodes=16)
            (folder/'before.json').write_text(json.dumps(before),encoding='utf-8')
            with (folder/'training.jsonl').open('w',encoding='utf-8') as handle:
                training = episode_rows(agent,window,seed+2000000,episodes,learn=True,handle=handle)
            assert agent.readout.updates==initial_updates+episodes and np.isfinite(agent.readout.weights).all()
            agent.save_checkpoint(folder/'endpoint.npz')
            record = dict(seed=seed,window_ms=window,initial_updates=initial_updates,
                          updates=agent.readout.updates,training=summary(training),before=summary(before))
            for phase,mode in [('after','live'),('after_zero','zero'),('after_wrong','wrong')]:
                rows = evaluate(agent,window,seed,mode=mode)
                (folder/(phase+'.json')).write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
                record[phase] = summary(rows)
            runs.append(record)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
            print(json.dumps(dict(seed=seed,window_ms=window,after=record['after'])),flush=True)
    assert sha256_file(source)==protocol['source_sha256']
    (output/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=runs),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=128)
    args = parser.parse_args()
    run(args.source or latest_path('data/runs/live-python'),args.output,args.episodes)
