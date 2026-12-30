from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class LIFNeuron:
    """Minimal leaky integrate-and-fire neuron model."""

    v_rest: float = -70.0
    v_threshold: float = -50.0
    v_reset: float = -65.0
    tau_m: float = 20.0
    voltage: float = -70.0
    current: float = 0.0
    spike: bool = False
    refractory: int = 0
    refractory_steps: int = 1

    def step(self, dt: float = 1.0) -> bool:
        if self.refractory > 0:
            self.refractory -= 1
            self.spike = False
            self.current = 0.0
            return False

        self.voltage += (-(self.voltage - self.v_rest) + self.current) * (dt / self.tau_m)
        self.spike = self.voltage >= self.v_threshold

        if self.spike:
            self.voltage = self.v_reset
            self.refractory = self.refractory_steps

        self.current = 0.0
        return self.spike


class LIFNetwork:
    """Simple population of LIF neurons with vectorized input handling."""

    def __init__(self, neurons: List[LIFNeuron]):
        self.neurons = list(neurons)
        self.inputs = np.zeros(len(self.neurons), dtype=float)
        self.activity = np.zeros(len(self.neurons), dtype=bool)

    def reset(self):
        self.inputs.fill(0.0)
        self.activity.fill(False)
        for neuron in self.neurons:
            neuron.voltage = neuron.v_rest
            neuron.current = 0.0
            neuron.spike = False
            neuron.refractory = 0

    def step(self, dt: float = 1.0):
        for idx, neuron in enumerate(self.neurons):
            neuron.current = self.inputs[idx]
            neuron.step(dt=dt)
            self.activity[idx] = neuron.spike

        return self.activity.copy()


__all__ = ["LIFNeuron", "LIFNetwork"]
