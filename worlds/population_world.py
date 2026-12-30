"""CodeWorld with two causal previous-program feedback channels."""

import numpy as np
from .code_world import CodeWorld


class PopulationCodeWorld(CodeWorld):
    def __init__(self, *args, **kwargs):
        self.previous_status = self.previous_reward = 0.0
        super().__init__(*args, **kwargs)
        self.observation_size += 2

    def observe(self):
        features = super().observe()
        features[-2:] = self.previous_status, self.previous_reward
        return features

    def reset(self):
        evaluation = getattr(self, "evaluation", None)
        if evaluation is not None:
            self.previous_status = 1.0 if evaluation.valid else -1.0
            self.previous_reward = float(np.clip(evaluation.reward, -1, 1))
        super().reset()
