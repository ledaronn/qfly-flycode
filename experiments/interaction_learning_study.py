"""Equal-width neural-product reward-learning comparison; no actor labels."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path,restore_live
from flycore.live_session import LiveSession
from flycore.neural_interactions import attach_interactions
from .window_learning_study import episode_rows,evaluate,summary


def run(source,output,episodes=128):
    if type(episodes) is not int or not 4<=episodes<=128 or episodes%4:raise ValueError('balanced budget 4..128 required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source_live_state.npz';snapshot.write_bytes(Path(source).read_bytes())
    protocol=dict(source=str(source),source_sha256=sha256_file(snapshot),seeds=[7,11,23],variants=['self','context'],
                  training_per_seed=episodes,before_episodes=16,after_episodes=32,control_episodes=32,
                  features=88,base='current + previous + first, 24 neural features',
                  self_products='current outer current, 64 features',context_products='current outer first, 64 features',
                  decision_ms=12,settling_ms=36,temperature=2,entropy_bonus=.05,self_imitation=False,
                  controls=['zero','wrong','drop_interactions'],
                  gate='Each new task >=25%; context beats self and own before; live beats paired zero/wrong/drop; identity retained; no timeouts.',
                  automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    sources=[__file__,'flycore/neural_interactions.py','flycore/neural_history.py','experiments/window_learning_study.py',
             'experiments/discovery_reinforcement.py','experiments/task_signal_study.py','flycore/readout.py','worlds/expression_world.py']
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2),encoding='utf-8')
    session=LiveSession(output=output/'bootstrap',resume=False);restore_live(session,snapshot)
    runs=[]
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            folder=output/f'seed-{seed}'/variant;folder.mkdir(parents=True)
            agent=copy.deepcopy(session.agent);agent.capture_spike_frames=False;agent.learning_enabled=True
            agent.rng=np.random.default_rng(seed+1000000)
            attach_interactions(agent,variant)
            agent.readout.temperature=2;agent.readout.entropy_bonus=.05;agent.readout.warmup_updates=0
            initial=agent.readout.updates
            before=evaluate(agent,12,seed,episodes=16)
            (folder/'before.json').write_text(json.dumps(before),encoding='utf-8')
            with (folder/'training.jsonl').open('w',encoding='utf-8') as handle:
                training=episode_rows(agent,12,seed+2000000,episodes,learn=True,handle=handle)
            assert agent.readout.updates==initial+episodes and np.isfinite(agent.readout.weights).all()
            agent.save_checkpoint(folder/'endpoint.npz')
            record=dict(seed=seed,variant=variant,initial_updates=initial,updates=agent.readout.updates,
                        before=summary(before),training=summary(training))
            for phase,mode in [('after','live'),('after_zero','zero'),('after_wrong','wrong')]:
                rows=evaluate(agent,12,seed,episodes=32,mode=mode)
                (folder/f'{phase}.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
                record[phase]=summary(rows)
            if variant=='context':
                dropped=copy.deepcopy(agent);dropped.disable_interactions=True
                rows=evaluate(dropped,12,seed,episodes=32)
                (folder/'after_drop_interactions.json').write_text(json.dumps(rows),encoding='utf-8')
                record['after_drop_interactions']=summary(rows)
            runs.append(record)
            (output/'progress.json').write_text(json.dumps(runs,indent=2),encoding='utf-8')
            print(json.dumps(dict(seed=seed,variant=variant,after=record['after'])),flush=True)
    (output/'report.json').write_text(json.dumps(dict(status='completed',protocol=protocol,runs=runs),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=128)
    args=parser.parse_args();run(args.source or latest_path('data/runs/live-python'),args.output,args.episodes)
