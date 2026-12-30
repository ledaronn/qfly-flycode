"""Research critic: per-task moving reward means, never actor inputs."""

import math


class TaskRewardReference:
    def __init__(self,tasks,initial=0.0,rate=.05):
        tasks=tuple(tasks)
        if (not tasks or len(set(tasks))!=len(tasks) or any(not isinstance(t,str) or not t for t in tasks)
                or not math.isfinite(initial) or not math.isfinite(rate) or not 0<rate<=1):
            raise ValueError('invalid reward reference settings')
        self.rate=rate
        self.baselines=dict.fromkeys(tasks,float(initial))
        self.counts=dict.fromkeys(tasks,0)

    def update_policy(self,readout,task,reward):
        if task not in self.baselines or not math.isfinite(reward) or not readout.decisions:
            raise ValueError('known task and completed sampled episode required')
        previous=readout.baseline
        baseline=self.baselines[task]
        readout.baseline=baseline
        try:metrics=readout.update(reward)
        except Exception:
            readout.baseline=previous
            raise
        self.baselines[task]=baseline+self.rate*(reward-baseline)
        self.counts[task]+=1
        # Explicit critic rate; baseline_rate remains unchanged in the actor.
        readout.baseline=self.baselines[task]
        return dict(**metrics,critic_task=task,critic_baseline_before=baseline,
                    critic_baseline_after=self.baselines[task])

    def state(self):
        return dict(format='task-reward-reference-v1',rate=self.rate,
                    baselines=self.baselines.copy(),counts=self.counts.copy())
