"""Research readout context from neural measurements within one program."""

import copy
from types import MethodType

import numpy as np

from .population import PopulationCore


class NeuralHistory:
    def __init__(self, width=8):
        if type(width) is not int or width<1:
            raise ValueError('positive feature width required')
        self.width = width
        self.reset()

    def reset(self):
        self.current = np.zeros(self.width)
        self.previous = np.zeros(self.width)
        self.first = np.zeros(self.width)
        self.steps = 0

    def push(self, activity):
        values = np.asarray(activity,dtype=float)
        if values.shape!=(self.width,) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
            raise ValueError('normalized neural features required')
        self.previous = self.current.copy()
        self.current = values.copy()
        if self.steps==0:self.first = values.copy()
        self.steps += 1

    def features(self, mode='history'):
        if mode=='history':return np.r_[self.current,self.previous,self.first]
        if mode=='repeat':return np.tile(self.current,3)
        raise ValueError('unknown neural context mode')


def expand_readout(readout):
    """Copy current weights/bias into 24 features, zero-initialize added weights.

    No learned weights, baseline or update counters are discarded. Pending
    episode traces must be reset by the research caller before expansion.
    """
    if readout.decisions or readout.weights.shape!=(8,9):
        raise ValueError('reset eight-feature readout required')
    expanded = copy.deepcopy(readout)
    expanded.weights = np.zeros((8,25))
    expanded.weights[:,:8] = readout.weights[:,:8]
    expanded.weights[:,-1] = readout.weights[:,-1]
    expanded.reset()
    return expanded


def history_reset(self):
    PopulationCore.reset(self)
    self.neural_history.reset()


def history_simulate(self,duration_ms):
    from experiments.task_signal_study import warmed_simulate
    result = warmed_simulate(self,duration_ms)
    scaled = self.neural_activity*self.feature_scale
    self.neural_history.push(scaled/(1+scaled))
    return result


def history_readout(self):
    if self.zero_readout_activity:return np.zeros(24)
    if self.disable_history:return np.r_[self.neural_history.current,np.zeros(16)]
    return self.neural_history.features(self.neural_context_mode)


def attach_history(agent,mode='history'):
    if mode not in ('history','repeat'):raise ValueError('unknown neural context mode')
    agent.reset()  # Research starts a new program; source checkpoint is untouched.
    agent.readout = expand_readout(agent.readout)
    agent.neural_history = NeuralHistory()
    agent.neural_context_mode = mode
    agent.disable_history = False
    agent.reset = MethodType(history_reset,agent)
    agent.simulate = MethodType(history_simulate,agent)
    agent.readout_activity = MethodType(history_readout,agent)
