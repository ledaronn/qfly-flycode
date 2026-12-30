"""Paired global vs per-task reward-reference comparison; actor labels absent."""

import argparse
import copy
import json
from pathlib import Path
from types import MethodType

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path,restore_live
from flycore.live_session import LiveSession
from flycore.task_reward_reference import TaskRewardReference
from flycore.training import run_episode
from worlds.python_world import ARITHMETIC_KINDS
from .discovery_reinforcement import make_world
from .task_signal_study import smooth_readout_activity,warmed_simulate
from .window_learning_study import evaluate,summary


def finish_with_task_reference(self,reward):
    if self.learning_enabled and self.condition not in ('frozen','frozen_readout'):
        self.last_learning_metrics=self.reward_reference.update_policy(self.readout,self.critic_world.active_task,reward)


def run(source,output,episodes=128):
    if type(episodes) is not int or not 4<=episodes<=128 or episodes%4:raise ValueError('balanced budget 4..128 required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(Path(source).read_bytes())
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],
                  variants=['global','per_task'],training_per_seed=episodes,before_episodes=16,
                  after_episodes=32,control_episodes=32,features=8,decision_ms=12,settling_ms=36,
                  shared='relative_v2, smooth neural output, expression grammar, temperature=2, entropy=.05',
                  critic='Per-task reward EWMA initialized from source global baseline, same .05 rate',
                  labels='Training task identity used only by reward critic after program generation, never actor observation/features/mask',
                  gate='Each new task >=25%; per-task beats global and own before; live beats paired zero/wrong; identity retained; no timeouts.',
                  self_imitation=False,automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources=[__file__,'flycore/task_reward_reference.py','flycore/readout.py','flycore/training.py',
             'experiments/window_learning_study.py','experiments/task_signal_study.py','experiments/discovery_reinforcement.py','worlds/expression_world.py']
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,snapshot)
    assert session.agent.readout.baseline_rate==.05
    runs=[]
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            folder=output/f'seed-{seed}'/variant;folder.mkdir(parents=True)
            agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
            agent.rng=np.random.default_rng(seed+1000000)
            agent.simulate=MethodType(warmed_simulate,agent);agent.readout_activity=MethodType(smooth_readout_activity,agent)
            agent.readout.temperature=2;agent.readout.entropy_bonus=.05;agent.readout.warmup_updates=0
            initial=agent.readout.updates
            before=evaluate(agent,12,seed,episodes=16)
            (folder/'before.json').write_text(json.dumps(before),encoding='utf-8')
            world=make_world('expression',seed+2000000)
            if variant=='per_task':
                agent.reward_reference=TaskRewardReference(ARITHMETIC_KINDS,agent.readout.baseline,.05)
                agent.critic_world=world
                agent.finish_episode=MethodType(finish_with_task_reference,agent)
            rows=[]
            with (folder/'training.jsonl').open('w',encoding='utf-8') as handle:
                for episode in range(1,episodes+1):
                    baseline=agent.readout.baseline
                    result=run_episode(agent,world,learn=True,mask_actions=True,max_actions=16,duration_ms=12)
                    row=dict(episode=episode,task=world.active_task,examples=world.task.examples,program=list(result.actions),
                             source=world.source,success=world.evaluation.success,reward=result.reward,status=world.evaluation.status,
                             hidden_success=None,hidden_status=None,simulation_steps=result.simulation_steps,
                             metrics=copy.deepcopy(agent.last_learning_metrics),
                             baseline_before=agent.last_learning_metrics.get('critic_baseline_before',baseline))
                    handle.write(json.dumps(row,allow_nan=False)+'\n');handle.flush();rows.append(row)
                    if episode%32==0:print(f'seed={seed} variant={variant} episode={episode}',flush=True)
            assert agent.readout.updates==initial+episodes and np.isfinite(agent.readout.weights).all()
            agent.save_checkpoint(folder/'endpoint.npz')
            if variant=='per_task':(folder/'critic.json').write_text(json.dumps(agent.reward_reference.state(),indent=2),encoding='utf-8')
            record=dict(seed=seed,variant=variant,initial_updates=initial,updates=agent.readout.updates,
                        training=summary(rows),before=summary(before))
            for phase,mode in [('after','live'),('after_zero','zero'),('after_wrong','wrong')]:
                measured=evaluate(agent,12,seed,episodes=32,mode=mode)
                (folder/f'{phase}.json').write_text(json.dumps(measured,allow_nan=False),encoding='utf-8')
                record[phase]=summary(measured)
            runs.append(record)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
            print(json.dumps(dict(seed=seed,variant=variant,after=record['after'])),flush=True)
    (output/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=runs),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=128)
    args=parser.parse_args();run(args.source or latest_path('data/runs/live-python'),args.output,args.episodes)
