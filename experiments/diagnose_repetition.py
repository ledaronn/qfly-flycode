"""Read-only repetition and matched-task neural probes from a live snapshot copy."""

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from flycore.live_checkpoint import latest_path, restore_live
from flycore.live_session import LiveSession
from worlds.curriculum import Task
from worlds.python_world import PythonCodeWorld, ARITHMETIC_KINDS, MIXED_SPLITS, target_for


def summarize_programs(rows):
    programs = Counter(tuple(row['program']) for row in rows)
    actions = Counter(action for row in rows for action in row['program'])
    total = len(rows)
    return dict(episodes=total, unique_programs=len(programs),
                unique_fraction=len(programs)/total if total else 0,
                dominant_fraction=max(programs.values(), default=0)/total if total else 0,
                empty_programs=sum(row.get('status', row.get('result', {}).get('status')) == 'no_output' for row in rows),
                actions=dict(actions), arithmetic_actions=sum(actions[k] for k in ('ADD','SUB','MUL')),
                top_programs=[dict(program=list(p), count=n) for p,n in programs.most_common(8)])


def probe(agent, *, blocks=12, duration_ms=12, warmup_ms=0):
    """All four tasks get identical x, prefix, feedback and initial LIF state.

    Prefixes are diagnostic interventions, never training demonstrations.
    Labels are used only by this diagnostic, not by the policy.
    """
    candidate = copy.deepcopy(agent)
    candidate.capture_spike_frames = False
    initial = candidate.readout.weights.copy()
    rng = np.random.default_rng(1701)
    rows = []
    for split in ('train','heldout'):
        for block in range(blocks):
            xs = rng.choice(MIXED_SPLITS[split][0], size=3, replace=False).tolist()
            for kind in ARITHMETIC_KINDS:
                world = PythonCodeWorld(kind, max_tokens=16)
                world.task = Task(2, kind, tuple((x,target_for(kind,x)) for x in xs), (), ())
                candidate.reset()
                for position, prefix_action in enumerate(('INPUT','CONST_1',None)):
                    observation = world.observe()
                    candidate.inject_observation(observation)
                    if position == 0 and warmup_ms:
                        candidate.simulate(warmup_ms)
                    candidate.simulate(duration_ms)
                    if not candidate.last_finite or candidate.last_voltage_min < -200 or candidate.last_voltage_max > 0:
                        raise RuntimeError('neural probe stability gate failed')
                    features = candidate.readout_activity()
                    _, probabilities = candidate.readout.distribution(features, world.action_mask())
                    rows.append(dict(split=split, block=block, task=kind, position=position,
                                     examples=world.task.examples, observation=observation.tolist(),
                                     raw_activity=candidate.neural_activity.tolist(), features=features.tolist(),
                                     probabilities=probabilities.tolist()))
                    if prefix_action:
                        world.program.append(prefix_action)
    assert np.array_equal(initial, candidate.readout.weights)
    summary = []
    for position in range(3):
        selected = [r for r in rows if r['position']==position]
        matched = []
        for split in ('train','heldout'):
            for block in range(blocks):
                group = [r for r in selected if r['split']==split and r['block']==block]
                f = np.array([r['features'] for r in group])
                p = np.array([r['probabilities'] for r in group])
                matched.append(dict(identical=bool(np.all(f==f[0])),
                                    feature_span=float(np.max(np.ptp(f,axis=0))),
                                    probability_span=float(np.max(np.ptp(p,axis=0)))))
        # Nearest centroid trained on train examples and scored on heldout examples.
        centers = np.array([np.mean([r['features'] for r in selected if r['split']=='train' and r['task']==k],axis=0)
                            for k in ARITHMETIC_KINDS])
        heldout = [r for r in selected if r['split']=='heldout']
        correct = sum(ARITHMETIC_KINDS[int(np.argmin(np.sum((centers-r['features'])**2,axis=1)))]==r['task'] for r in heldout)
        summary.append(dict(position=position, paired_blocks=len(matched),
                            identical_task_features=sum(r['identical'] for r in matched),
                            mean_feature_span=float(np.mean([r['feature_span'] for r in matched])),
                            mean_probability_span=float(np.mean([r['probability_span'] for r in matched])),
                            heldout_nearest_centroid_accuracy=correct/len(heldout), chance=.25,
                            feature_saturation=float(np.mean(np.array([r['features'] for r in selected])>=1))))
    return dict(warmup_ms=warmup_ms, summary=summary, rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    args=parser.parse_args()
    source=args.source or latest_path('data/runs/live-python')
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot=args.output/'source_live_state.npz'
    data=source.read_bytes(); snapshot.write_bytes(data)
    session=LiveSession(output=args.output/'bootstrap',resume=False)
    restore_live(session,snapshot)
    log=source.parent/'episodes.jsonl'
    rows=[json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    rows=[r for r in rows if r['episode']<=session.episode]
    (args.output/'source_episodes.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    report=dict(source=str(source),sha256=hashlib.sha256(data).hexdigest(),source_episode=session.episode,
                recent=summarize_programs(rows[-40:]),
                readout={k:getattr(session.agent.readout,k) for k in ('temperature','entropy_bonus','baseline','updates')},
                probe=probe(session.agent,duration_ms=session.config['duration_ms']))
    (args.output/'diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v if k!='probe' else v['summary'] for k,v in report.items()},indent=2),flush=True)


if __name__=='__main__':
    main()
