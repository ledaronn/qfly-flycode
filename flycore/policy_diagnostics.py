"""Read-only policy and recent-program telemetry; never samples or learns."""

from collections import Counter
import numpy as np


def decision_snapshot(agent, mask, position):
    features = agent.readout_activity()
    _, probabilities = agent.readout.distribution(features, mask)
    nonzero = probabilities[probabilities > 0]
    entropy = -float(np.sum(nonzero*np.log(nonzero)))
    choices = int(np.count_nonzero(mask))
    return dict(position=position, probabilities=probabilities.tolist(),
                allowed=np.asarray(mask,dtype=bool).tolist(), features=features.tolist(),
                entropy=entropy, normalized_entropy=entropy/np.log(choices) if choices>1 else 0.0,
                max_probability=float(probabilities.max()), selected=None)


def repetition_snapshot(rows):
    rows=rows[-40:]
    programs=Counter(tuple(r['program']) for r in rows)
    count=len(rows)
    return dict(episodes=count, unique_programs=len(programs),
                repeat_fraction=1-len(programs)/count if count else 0.0,
                dominant_fraction=max(programs.values(),default=0)/count if count else 0.0,
                empty_outputs=sum(r['status']=='no_output' for r in rows),
                successes=sum(r['success'] for r in rows),
                arithmetic_commands=sum(t in ('ADD','SUB','MUL') for r in rows for t in r['program']))
