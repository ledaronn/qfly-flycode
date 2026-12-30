"""Diagnose information lost by averaging output neurons; never train the actor."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from flycore.neural_features import grouped_spike_rates
from worlds.curriculum import Task
from worlds.example_world import EncodedWorld
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS, target_for
from .train_mixed_python import checked_simulate


def ridge_probe(train, labels, held, alpha=1.0):
    """Fixed diagnostic only: fit scaling and linear labels on train inputs."""
    train, held = np.asarray(train), np.asarray(held)
    if (train.ndim != 2 or held.ndim != 2 or train.shape[1] != held.shape[1]
            or len(labels) != len(train) or not np.isfinite(train).all()
            or not np.isfinite(held).all() or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError('invalid diagnostic inputs')
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1)
    x = np.c_[(train-mean)/scale, np.ones(len(train))]
    y = np.eye(len(ARITHMETIC_KINDS))[labels]
    penalty = np.eye(x.shape[1])*alpha
    penalty[-1, -1] = 0
    weights = np.linalg.solve(x.T@x+penalty, x.T@y)
    return np.argmax(np.c_[(held-mean)/scale, np.ones(len(held))]@weights, axis=1)


def scores(rows, key, position):
    train = [r for r in rows if r['split']=='train' and r['position']==position]
    held = [r for r in rows if r['split']=='heldout' and r['position']==position]
    labels = [ARITHMETIC_KINDS.index(r['task']) for r in train]
    predictions = ridge_probe([r[key] for r in train], labels, [r[key] for r in held])
    correct = sum(ARITHMETIC_KINDS[p]==r['task'] for p,r in zip(predictions, held))
    return dict(correct=int(correct), total=len(held), accuracy=correct/len(held),
                confusion={k:{q:sum(r['task']==k and ARITHMETIC_KINDS[p]==q
                                   for p,r in zip(predictions, held))
                              for q in ARITHMETIC_KINDS} for k in ARITHMETIC_KINDS})


def run(source, output, decision_ms=12):
    if type(decision_ms) is not int or decision_ms not in (12,36):
        raise ValueError('predefined 12 or 36 ms decision window required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'source_live_state.npz'
    snapshot.write_bytes(Path(source).read_bytes())
    protocol = dict(source=str(source), source_sha256=sha256_file(snapshot),
                    seeds=[1701,1702,1703], blocks_per_split=20, groups=[1,4,8,16],
                    encoding='relative_v2', warmup_ms=36, decision_ms=decision_ms,
                    prefixes=['INPUT','CONST_1'], diagnostic_only=True,
                    classifier='Train-standardized ridge, alpha=1, train labels only',
                    note='Prefixes and supervised labels are diagnostics, never actor demonstrations.',
                    automatic_promotion=False)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (output/'source_hashes.json').write_text(json.dumps({p:sha256_file(p) for p in
        (__file__,'flycore/neural_features.py','worlds/example_world.py','flycore/population.py')},indent=2),encoding='utf-8')
    session = LiveSession(output=output/'bootstrap', resume=False)
    restore_live(session,snapshot)
    agent = copy.deepcopy(session.agent)
    agent.capture_spike_frames = False
    weights = agent.readout.weights.copy()
    updates = agent.readout.updates
    summaries = []
    for seed in protocol['seeds']:
        rng = np.random.default_rng(seed)
        rows = []
        for split in ('train','heldout'):
            for block in range(protocol['blocks_per_split']):
                xs = list(map(int,rng.choice(MIXED_SPLITS[split][0],size=3,replace=False)))
                for kind in ARITHMETIC_KINDS:
                    world = EncodedWorld(kind,encoding='relative_v2',require_output=True,max_tokens=16)
                    world.task = Task(2,kind,tuple((x,target_for(kind,x)) for x in xs),(),())
                    agent.reset()
                    for position, token in enumerate(('INPUT','CONST_1',None)):
                        agent.inject_observation(world.observe())
                        if position==0:checked_simulate(agent,36)
                        checked_simulate(agent,decision_ms)
                        row = dict(split=split,block=block,task=kind,position=position,
                                   examples=world.task.examples,ticks=agent.simulation_steps)
                        for groups in protocol['groups']:
                            raw = grouped_spike_rates(agent,groups)
                            row[f'groups_{groups}'] = raw.tolist()
                        np.testing.assert_allclose(row['groups_1'],agent.neural_activity)
                        # Existing research signal, compared on identical LIF windows.
                        scaled = agent.neural_activity*agent.feature_scale
                        row['smooth_8'] = (scaled/(1+scaled)).tolist()
                        row['zero'] = np.zeros(8).tolist()
                        rows.append(row)
                        if token:world.program.append(token)
        (output/f'seed-{seed}.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf-8')
        summary = dict(seed=seed,positions={str(p):{key:scores(rows,key,p) for key in
            ['smooth_8','groups_1','groups_4','groups_8','groups_16','zero']} for p in range(3)})
        summaries.append(summary)
        print(json.dumps(summary),flush=True)
    np.testing.assert_array_equal(weights,agent.readout.weights)
    assert updates==agent.readout.updates and sha256_file(source)==protocol['source_sha256']
    (output/'report.json').write_text(json.dumps(dict(protocol=protocol,runs=summaries,
        weights_unchanged=True,updates_unchanged=True,source_unchanged=True),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--decision-ms',type=int,choices=(12,36),default=12)
    args = parser.parse_args()
    run(args.source or latest_path('data/runs/live-python'),args.output,args.decision_ms)
