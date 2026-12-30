"""Research readout routing by decision position; no task identity required."""

import copy
from types import MethodType

import numpy as np

from .population import PopulationCore


def role_features(activity,position,mode='roles',*,zero_neural=False,swap=False):
    values=np.asarray(activity,dtype=float)
    if (values.shape!=(8,) or not np.isfinite(values).all() or np.any((values<0)|(values>1))
            or type(position) is not int or position<0 or mode not in ('roles','shared')):
        raise ValueError('normalized eight features and valid position/mode required')
    block=np.r_[np.zeros(8) if zero_neural else values,1.]
    if mode=='shared':return np.tile(block/np.sqrt(2),2)
    features=np.zeros(18)
    role=int(position!=0)^int(swap)
    features[9*role:9*(role+1)]=block
    return features


def expand_role_readout(readout,mode='roles'):
    if readout.decisions or readout.weights.shape!=(8,9) or not readout.include_bias or mode not in ('roles','shared'):
        raise ValueError('reset eight-feature biased readout and known mode required')
    expanded=copy.deepcopy(readout)
    expanded.include_bias=False
    expanded.weights=np.zeros((8,19))
    block=readout.weights/(np.sqrt(2) if mode=='shared' else 1.)
    expanded.weights[:,:9]=block;expanded.weights[:,9:18]=block
    expanded.reset()
    return expanded


def role_reset(self):
    PopulationCore.reset(self)
    self.role_position=0;self.role_trace=[]


def role_readout_activity(self):
    scaled=self.neural_activity*self.feature_scale
    return role_features(scaled/(1+scaled),self.role_position,self.role_mode,
                         zero_neural=self.zero_readout_activity,swap=self.swap_roles)


def role_decode(self,action_mask=None,*,deterministic=False):
    features=self.readout_activity()
    selected=self.readout.select(features,self.rng,mask=action_mask,deterministic=deterministic)
    scaled=self.neural_activity*self.feature_scale
    mask=np.ones(len(self.actions),dtype=bool) if action_mask is None else np.asarray(action_mask,dtype=bool)
    self.role_trace.append(dict(position=self.role_position,activity=(scaled/(1+scaled)).tolist(),
                                features=features.tolist(),mask=mask.tolist(),action=int(selected)))
    self.role_position+=1
    return self.actions[selected]


def attach_role_readout(agent,mode='roles'):
    if mode not in ('roles','shared'):raise ValueError('unknown routing mode')
    agent.reset()
    agent.readout=expand_role_readout(agent.readout,mode)
    agent.role_mode=mode;agent.role_position=0;agent.role_trace=[];agent.swap_roles=False
    agent.reset=MethodType(role_reset,agent)
    agent.readout_activity=MethodType(role_readout_activity,agent)
    agent.decode_action=MethodType(role_decode,agent)
    from experiments.task_signal_study import warmed_simulate
    agent.simulate=MethodType(warmed_simulate,agent)
