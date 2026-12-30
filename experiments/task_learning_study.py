"""Bounded task-learning comparison with zero-signal and wrong-example controls."""

import argparse
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path,restore_live
from flycore.live_session import LiveSession
from flycore.training import run_episode
from worlds.python_world import ARITHMETIC_KINDS,target_for
from worlds.example_encoding import encode_pair
from .task_signal_study import EncodedWorld,smooth_readout_activity,warmed_simulate
from .train_mixed_python import checked_simulate


class WrongExamplesWorld(EncodedWorld):
    def observe(self):
        observation=super().observe()
        wrong=ARITHMETIC_KINDS[(ARITHMETIC_KINDS.index(self.active_task)+1)%4]
        for i,(x,_) in enumerate(self.task.examples):
            observation[5+2*i:7+2*i]=encode_pair(x,target_for(wrong,x),self.encoding)
        return observation


def episode_rows(agent,variant,*,seed,episodes,learn=False,intervention='live'):
    if intervention not in ('live','zero','wrong_examples'):raise ValueError('unknown intervention')
    if learn and intervention!='live':raise ValueError('controls cannot train')
    if type(episodes) is not int or episodes<=0 or episodes%4:raise ValueError('whole four-task blocks required')
    world_cls=WrongExamplesWorld if intervention=='wrong_examples' else EncodedWorld
    world=world_cls('arithmetic',seed=seed,split='train' if learn else 'heldout',max_tokens=16,
                    require_output=True,encoding='relative_v2' if variant=='relative_smooth_warm' else 'absolute_v1')
    agent.zero_readout_activity=intervention=='zero'
    rows=[]
    for i in range(episodes):
        result=run_episode(agent,world,duration_ms=12,learn=learn,max_actions=16,mask_actions=True)
        hidden=world.evaluator.evaluate(world.program,world.task,hidden=True) if not learn else None
        rows.append(dict(episode=i+1,task=world.active_task,examples=world.task.examples,
                         program=list(result.actions),source=world.source,visible_success=world.evaluation.success,
                         hidden_success=None if hidden is None else hidden.success,
                         hidden_accuracy=None if hidden is None else hidden.pass_fraction,
                         reward=world.evaluation.reward,status=world.evaluation.status,
                         hidden_status=None if hidden is None else hidden.status,
                         simulation_steps=result.simulation_steps,metrics=copy.deepcopy(agent.last_learning_metrics)))
    return rows


def summarize(rows):
    evaluated=all(r['hidden_success'] is not None for r in rows)
    return dict(episodes=len(rows),visible_successes=sum(r['visible_success'] for r in rows),
                hidden_successes=sum(r['hidden_success'] for r in rows) if evaluated else None,
                executable=sum(r['status']=='ok' for r in rows),
                timeouts=sum(r['status']=='timeout' or r['hidden_status']=='timeout' for r in rows),
                per_task={k:dict(attempts=sum(r['task']==k for r in rows),
                                 hidden_successes=sum(r['hidden_success'] for r in rows if r['task']==k) if evaluated else None,
                                 visible_successes=sum(r['visible_success'] for r in rows if r['task']==k))
                          for k in ARITHMETIC_KINDS})


def evaluate(agent,variant,seed,episodes=64,intervention='live'):
    candidate=copy.deepcopy(agent);candidate.rng=np.random.default_rng(seed+8000000)
    initial=candidate.readout.weights.copy();updates=candidate.readout.updates
    rows=episode_rows(candidate,variant,seed=seed+9000000,episodes=episodes,intervention=intervention)
    assert np.array_equal(initial,candidate.readout.weights) and candidate.readout.updates==updates
    return rows


def run(source,output,episodes=128):
    if type(episodes) is not int or not 4<=episodes<=256 or episodes%4:
        raise ValueError('training budget must be 4..256 and balanced')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(Path(source).read_bytes())
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],
                  variants=['control','relative_smooth_warm'],training_per_seed=episodes,
                  before_episodes=32,after_episodes=64,control_episodes=32,
                  evaluation_interventions=['live','zero','wrong_examples'],max_tokens=16,
                  task='arithmetic',shared_stage_cue=2,exploration=dict(temperature=2,entropy_bonus=.05,require_output=True),
                  reward='Unchanged signed evaluator reward; no correct programs or task labels in policy input.',
                  gate='Every new task pooled heldout success >= 50%; live > zero and wrong-example controls; identity >= control; no extra timeouts.',
                  note='Small research comparison. Bundle changes encoding, feature transform and first-decision delay; probe ablations separate signal effects.',
                  automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources=[__file__,'experiments/task_signal_study.py','worlds/example_encoding.py','worlds/python_world.py','worlds/python_worker.py','flycore/population.py','flycore/readout.py','flycore/training.py']
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,snapshot)
    runs=[]
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            folder=output/f'seed-{seed}'/variant;folder.mkdir(parents=True)
            agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
            agent.rng=np.random.default_rng(seed+1000000)
            agent.readout.temperature=2;agent.readout.entropy_bonus=.05;agent.readout.warmup_updates=0
            agent.simulate=MethodType(warmed_simulate if variant=='relative_smooth_warm' else checked_simulate,agent)
            if variant=='relative_smooth_warm':agent.readout_activity=MethodType(smooth_readout_activity,agent)
            initial_updates=agent.readout.updates
            before=evaluate(agent,variant,seed,32)
            training=episode_rows(agent,variant,seed=seed+2000000,episodes=episodes,learn=True)
            assert agent.readout.updates==initial_updates+episodes and np.isfinite(agent.readout.weights).all()
            agent.save_checkpoint(folder/'endpoint.npz')
            phases=dict(before=before,training=training)
            for name,intervention in [('after','live'),('after_zero','zero'),('after_wrong','wrong_examples')]:
                phases[name]=evaluate(agent,variant,seed,64 if name=='after' else 32,intervention)
            record=dict(seed=seed,variant=variant,updates=agent.readout.updates,
                        initial_updates=initial_updates,training_episodes=episodes)
            for phase,rows in phases.items():
                (folder/(phase+'.json')).write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
                record[phase]=summarize(rows)
            runs.append(record)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
            print(json.dumps(dict(seed=seed,variant=variant,after=record['after']['per_task'],timeouts=record['after']['timeouts'])),flush=True)
    assert sha256_file(snapshot)==protocol['source_sha256']
    (output/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=runs),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=128)
    args=parser.parse_args()
    run(args.source or latest_path('data/runs/live-python'),args.output,args.episodes)
