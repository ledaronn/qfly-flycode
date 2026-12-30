"""Read-only diagnostics of recorded policy-gradient decisions and rewards."""

import copy

import numpy as np

from .self_imitation import trajectory_log_probability


class RecordedChoice:
    def __init__(self,action):self.action=action

    def choice(self,size,*,p):
        if type(self.action) is not int or not 0<=self.action<size or p[self.action]<=0:
            raise ValueError('recorded action must be allowed')
        return self.action


def record_trace(readout,trace):
    """Reconstruct gradients from the agent's own logged actions; no sampling."""
    candidate=copy.deepcopy(readout)
    candidate.reset()
    if not trace:raise ValueError('recorded trajectory required')
    for state in trace:
        mask=np.asarray(state['mask'],dtype=bool)
        candidate.select(state['activity'],RecordedChoice(state['action']),mask=mask)
    return candidate


def update_diagnostics(readout,trace,reward,anchors=None):
    """Return an updated diagnostic copy and measured effects on frozen traces.

    Counterfactuals are measurements only, never used for actor training. Bias
    and neural-weight effects are separate interventions, not additive shares.
    """
    before=record_trace(readout,trace)
    if not np.isfinite(reward):raise ValueError('finite reward required')
    baseline=before.baseline
    logp=trajectory_log_probability(before,trace)
    probabilities=[float(before.distribution(s['activity'],np.asarray(s['mask'],dtype=bool))[1][s['action']]) for s in trace]
    actual=copy.deepcopy(before);metrics=actual.update(reward)
    reward_only=copy.deepcopy(before)
    reward_only.entropy_bonus=reward_only.warmup_entropy_bonus=0
    reward_only.update(reward)
    entropy_only=copy.deepcopy(before);entropy_only.update(baseline)
    step=actual.weights-before.weights
    bias_only=copy.deepcopy(before);bias_only.weights[:,-1]+=step[:,-1]
    neural_only=copy.deepcopy(before);neural_only.weights[:,:-1]+=step[:,:-1]
    after_probabilities=[float(actual.distribution(s['activity'],np.asarray(s['mask'],dtype=bool))[1][s['action']]) for s in trace]
    effects={name:trajectory_log_probability(policy,trace)-logp for name,policy in
             [('actual',actual),('reward_only',reward_only),('entropy_only',entropy_only),
              ('bias_only',bias_only),('neural_only',neural_only)]}
    anchor_effects={key:trajectory_log_probability(actual,anchor)-trajectory_log_probability(before,anchor)
                    for key,anchor in (anchors or {}).items()}
    return actual,dict(reward=float(reward),baseline_before=float(baseline),baseline_after=float(actual.baseline),
                       advantage=metrics['advantage'],negative_reward_positive_advantage=bool(reward<0 and metrics['advantage']>0),
                       logp_before=logp,logp_after=trajectory_log_probability(actual,trace),effects=effects,
                       selected_probability_before=probabilities,selected_probability_after=after_probabilities,
                       bias_step_norm=float(np.linalg.norm(step[:,-1])),neural_step_norm=float(np.linalg.norm(step[:,:-1])),
                       anchor_effects=anchor_effects,metrics=metrics)
