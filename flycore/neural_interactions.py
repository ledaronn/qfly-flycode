"""Research products of measured current and first-decision neural features."""

import copy
from types import MethodType

import numpy as np

from .neural_history import attach_history


def interaction_features(history,mode='context'):
    if mode not in ('context','self'):raise ValueError('unknown interaction mode')
    partner=history.first if mode=='context' else history.current
    products=np.outer(history.current,partner).ravel()
    return np.r_[history.features(),products]


def interaction_readout(self):
    if self.zero_readout_activity:return np.zeros(88)
    features=interaction_features(self.neural_history,self.interaction_mode)
    if self.disable_interactions:features[24:]=0
    return features


def attach_interactions(agent,mode='context'):
    if mode not in ('context','self'):raise ValueError('unknown interaction mode')
    attach_history(agent)
    expanded=copy.deepcopy(agent.readout)
    expanded.weights=np.zeros((8,89))
    expanded.weights[:,:24]=agent.readout.weights[:,:24]
    expanded.weights[:,-1]=agent.readout.weights[:,-1]
    expanded.reset()
    agent.readout=expanded
    agent.interaction_mode=mode
    agent.disable_interactions=False
    agent.readout_activity=MethodType(interaction_readout,agent)
