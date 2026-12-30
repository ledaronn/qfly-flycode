from __future__ import annotations


class EligibilityTrace:
    """Minimal eligibility trace with exponential decay."""

    def __init__(self, tau: float = 2.0):
        self.tau = tau
        self.value = 0.0

    def update(self, pre_spike: bool = False, post_spike: bool = False, dt: float = 1.0) -> float:
        if pre_spike and post_spike:
            self.value = 1.0
        else:
            self.value *= 0.5 ** (dt / max(self.tau, 1e-6))
        return self.value


class RewardModulatedPlasticity:
    """Very small reward-modulated Hebbian-like update."""

    def __init__(self, learning_rate: float = 0.1):
        self.learning_rate = learning_rate

    def apply(self, weight: float, eligibility: float, reward: float) -> float:
        delta = self.learning_rate * reward * eligibility
        return weight + delta


__all__ = ["EligibilityTrace", "RewardModulatedPlasticity"]
