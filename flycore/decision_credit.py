"""Frozen-trace decomposition of episodic credit; diagnostic copies only."""

import numpy as np

from .reward_diagnostics import record_trace


def decision_credit(readout,trace,reward):
    before=record_trace(readout,trace)
    gradients=[];entropies=[];probabilities=[]
    for state in trace:
        features,p=before.distribution(state['activity'],np.asarray(state['mask'],dtype=bool))
        residual=-p.copy();residual[state['action']]+=1
        gradients.append(np.outer(residual,features)/before.temperature)
        logs=np.log(np.maximum(p,np.finfo(float).tiny));entropy=-float(p@logs)
        entropies.append(np.outer(-p*(logs+entropy),features)/before.temperature)
        probabilities.append(float(p[state['action']]))
    gradients=np.asarray(gradients);entropies=np.asarray(entropies)
    np.testing.assert_allclose(gradients.sum(axis=0),before.eligibility,rtol=0,atol=1e-12)
    np.testing.assert_allclose(entropies.sum(axis=0),before.entropy_gradient,rtol=0,atol=1e-12)
    advantage=reward-before.baseline;bonus=before.effective_entropy_bonus
    combined=advantage*gradients+bonus*entropies
    norm=float(np.linalg.norm(combined.sum(axis=0)))
    actual=record_trace(readout,trace);metrics=actual.update(reward)
    factor=before.learning_rate*min(1.,before.max_gradient_norm/max(norm,1e-12))*metrics['update_scale']
    components=combined*factor
    step=actual.weights-before.weights
    np.testing.assert_allclose(components.sum(axis=0),step,rtol=0,atol=1e-12)
    # Exact weight-step decomposition, first-order log-probability effects only.
    flat=gradients.reshape(len(trace),-1)
    gram=flat@flat.T
    linear_effects=flat@components.reshape(len(trace),-1).T
    decisions=[]
    for i,state in enumerate(trace):
        p=float(actual.distribution(state['activity'],np.asarray(state['mask'],dtype=bool))[1][state['action']])
        delta=float(np.log(max(p,np.finfo(float).tiny))-np.log(max(probabilities[i],np.finfo(float).tiny)))
        decisions.append(dict(position=i,action=state['action'],forced=sum(state['mask'])==1,
                              probability_before=probabilities[i],probability_after=p,
                              actual_logp_delta=delta,linear_logp_delta=float(linear_effects[i].sum()),
                              own_linear_effect=float(linear_effects[i,i]),
                              other_linear_effect=float(linear_effects[i].sum()-linear_effects[i,i]),
                              gradient_norm=float(np.linalg.norm(gradients[i])),
                              step_component_norm=float(np.linalg.norm(components[i]))))
    return actual,dict(advantage=float(advantage),baseline_before=float(before.baseline),
                       baseline_after=float(actual.baseline),metrics=metrics,decisions=decisions,
                       gradient_gram=gram.tolist(),linear_effect_matrix=linear_effects.tolist(),
                       step_reconstruction_error=float(np.max(np.abs(components.sum(axis=0)-step))))
