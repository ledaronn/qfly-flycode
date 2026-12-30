"""Bounded research replay of the agent's own successful neural trajectories."""

import numpy as np


def trajectory_log_probability(readout, trace):
    total=0.0
    for state in trace:
        _,p=readout.distribution(state['activity'],np.asarray(state['mask'],dtype=bool))
        if type(state['action']) is not int or not 0<=state['action']<len(p) or not state['mask'][state['action']]:
            raise ValueError('self-imitation target is not an allowed action')
        total+=float(np.log(max(p[state['action']],np.finfo(float).tiny)))
    return total


def reinforce_success(readout, trace, *, learning_rate=.03, max_step_norm=.1):
    """Self-imitation is an extra, off-policy CE step, not an RL episode.

    Only cached neural outputs are inputs. The caller must only supply its own
    successfully evaluated training trajectory. Baseline, RNG, eligibility and
    episode/update counters are untouched; extra optimizer steps are logged.
    """
    if not trace or not np.isfinite([learning_rate,max_step_norm]).all() or min(learning_rate,max_step_norm)<=0:
        raise ValueError('invalid self-imitation trace or step settings')
    before=trajectory_log_probability(readout,trace)
    gradient=np.zeros_like(readout.weights)
    for state in trace:
        mask=np.asarray(state['mask'],dtype=bool)
        features,p=readout.distribution(state['activity'],mask)
        action=state['action']
        if type(action) is not int or not 0<=action<len(p) or not mask[action]:
            raise ValueError('self-imitation target is not an allowed action')
        residual=-p;residual[action]+=1
        gradient+=np.outer(residual,features)/readout.temperature
    gradient/=len(trace)
    if readout.freeze_bias:
        gradient[:, -1] = 0.0
    step=learning_rate*gradient
    norm=float(np.linalg.norm(step))
    step*=min(1.0,max_step_norm/max(norm,1e-12))
    readout.weights+=step
    return dict(before_log_probability=before,after_log_probability=trajectory_log_probability(readout,trace),
                weight_step_norm=float(np.linalg.norm(step)),optimizer_steps=1)
