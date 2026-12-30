"""An episodic, reward-trained softmax readout over neural activity.

The gradient is for the sampled action, not for all coactive output neurons.
This is a conventional policy-gradient readout, not biological STDP.
"""

import math

import numpy as np


class RewardReadout:
    def __init__(self, neurons, actions, *, learning_rate=0.1, baseline_rate=0.05,
                 entropy_bonus=0.01, temperature=1.0, max_gradient_norm=5.0,
                 warmup_updates=0, warmup_entropy_bonus=None, max_policy_kl=None,
                 policy_kl_min_baseline=None, include_bias=True, freeze_bias=False,
                 activity_center=None):
        if type(include_bias) is not bool:
            raise ValueError("include_bias must be boolean")
        if type(freeze_bias) is not bool:
            raise ValueError("freeze_bias must be boolean")
        self.include_bias = include_bias
        self.freeze_bias = freeze_bias
        if activity_center is not None:
            center = np.asarray(activity_center, dtype=float)
            if center.shape != (neurons,) or not np.isfinite(center).all() or np.any(center < 0) or np.any(center > 1):
                raise ValueError("activity_center must have shape (neurons,) with values in [0, 1]")
            activity_center = center.copy()
        self.activity_center = activity_center
        warmup_entropy_bonus = entropy_bonus if warmup_entropy_bonus is None else warmup_entropy_bonus
        values = (learning_rate, baseline_rate, entropy_bonus, temperature,
                  max_gradient_norm, warmup_entropy_bonus)
        if not np.isfinite(values).all() or min(learning_rate, entropy_bonus, warmup_entropy_bonus) < 0:
            raise ValueError("readout settings must be finite and rates nonnegative")
        if not 0 < baseline_rate <= 1 or min(temperature, max_gradient_norm) <= 0:
            raise ValueError("invalid readout baseline rate, temperature or gradient bound")
        if type(warmup_updates) is not int or warmup_updates < 0:
            raise ValueError("warmup_updates must be a nonnegative integer")
        if max_policy_kl is not None and (not math.isfinite(max_policy_kl) or max_policy_kl <= 0):
            raise ValueError("max_policy_kl must be positive and finite, or None")
        if policy_kl_min_baseline is not None:
            if not math.isfinite(policy_kl_min_baseline) or max_policy_kl is None:
                raise ValueError("policy_kl_min_baseline requires a finite threshold and max_policy_kl")
        self.learning_rate = learning_rate
        self.baseline_rate = baseline_rate
        self.entropy_bonus = entropy_bonus
        self.warmup_updates = warmup_updates
        self.warmup_entropy_bonus = warmup_entropy_bonus
        self.temperature = temperature
        self.max_gradient_norm = max_gradient_norm
        self.max_policy_kl = max_policy_kl
        self.policy_kl_min_baseline = policy_kl_min_baseline
        self.weights = np.zeros((actions, neurons + 1), dtype=float)
        self.baseline = 0.0
        self.updates = 0
        self.reset()

    @property
    def effective_entropy_bonus(self):
        return self.warmup_entropy_bonus if self.updates < self.warmup_updates else self.entropy_bonus

    @property
    def policy_constraint_active(self):
        return self.max_policy_kl is not None and (self.policy_kl_min_baseline is None
                                                 or self.baseline >= self.policy_kl_min_baseline)

    def reset(self):
        self.eligibility = np.zeros_like(self.weights)
        self.entropy_gradient = np.zeros_like(self.weights)
        self.log_probability = 0.0
        self.entropy_sum = 0.0
        self.decisions = 0
        self.state_features = np.empty((0, self.weights.shape[1]), dtype=float)
        self.old_probabilities = np.empty((0, self.weights.shape[0]), dtype=float)
        self.action_masks = np.empty((0, self.weights.shape[0]), dtype=bool)

    def center_around(self, center):
        """Fold W @ center into bias so centering preserves the initial policy."""
        if not self.include_bias:
            raise ValueError("policy-preserving centering requires include_bias=True")
        if self.activity_center is not None:
            raise RuntimeError("readout is already centered")
        if self.decisions:
            raise RuntimeError("cannot center readout mid-episode")
        center = np.asarray(center, dtype=float)
        neurons = self.weights.shape[1] - 1
        if center.shape != (neurons,) or not np.isfinite(center).all() or np.any(center < 0) or np.any(center > 1):
            raise ValueError("activity_center must have shape (neurons,) with values in [0, 1]")
        self.weights[:, -1] += self.weights[:, :-1] @ center
        self.activity_center = center.copy()

    def distribution(self, activity, mask=None):
        activity = np.asarray(activity, dtype=float)
        if activity.shape != (self.weights.shape[1] - 1,) or not np.isfinite(activity).all():
            raise ValueError("readout activity has wrong shape or nonfinite values")
        if np.any(activity < 0) or np.any(activity > 1):
            raise ValueError("readout activity must be normalized to [0, 1]")
        mask = np.ones(len(self.weights), dtype=bool) if mask is None else np.asarray(mask)
        if mask.dtype != bool or mask.shape != (len(self.weights),) or not mask.any():
            raise ValueError("action mask must be a nonempty boolean action vector")
        centered = activity if self.activity_center is None else activity - self.activity_center
        features = np.append(centered, float(self.include_bias))
        logits = self.weights @ features / self.temperature
        probabilities = np.zeros(len(self.weights), dtype=float)
        probabilities[mask] = np.exp(logits[mask] - np.max(logits[mask]))
        probabilities /= probabilities.sum()
        return features, probabilities

    def select(self, activity, rng, *, mask=None, deterministic=False):
        features, probabilities = self.distribution(activity, mask)
        if deterministic:
            # Fixed tie breaking is intentional in greedy evaluation.
            return int(np.argmax(probabilities))
        selected = int(rng.choice(len(probabilities), p=probabilities))
        if self.max_policy_kl is not None:
            action_mask = np.ones(len(probabilities), dtype=bool) if mask is None else np.asarray(mask)
            self.state_features = np.vstack((self.state_features, features))
            self.old_probabilities = np.vstack((self.old_probabilities, probabilities))
            self.action_masks = np.vstack((self.action_masks, action_mask))
        residual = -probabilities.copy()
        residual[selected] += 1
        self.eligibility += np.outer(residual, features) / self.temperature
        logp = np.log(np.maximum(probabilities, np.finfo(float).tiny))
        entropy = -float(probabilities @ logp)
        entropy_residual = -probabilities * (logp + entropy)
        self.entropy_gradient += np.outer(entropy_residual, features) / self.temperature
        self.log_probability += float(logp[selected])
        self.entropy_sum += entropy
        self.decisions += 1
        return selected

    def _maximum_kl(self, weights):
        """Largest old-to-new KL over states actually visited in this episode."""
        logits = self.state_features @ weights.T / self.temperature
        logits = np.where(self.action_masks, logits, -np.inf)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probabilities = np.where(self.action_masks, log_probabilities, 0.0)
        old_logs = np.log(np.maximum(self.old_probabilities, np.finfo(float).tiny))
        divergences = np.sum(self.old_probabilities * (old_logs - log_probabilities), axis=1)
        value = float(np.max(divergences))
        return max(0.0, value) if math.isfinite(value) else math.inf

    def update(self, reward):
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
        if not self.decisions:
            raise RuntimeError("readout update requires sampled actions")
        advantage = reward - self.baseline
        entropy_bonus = self.effective_entropy_bonus
        gradient = advantage * self.eligibility + entropy_bonus * self.entropy_gradient
        if self.freeze_bias:
            gradient[:, -1] = 0.0
        norm = float(np.linalg.norm(gradient))
        gradient *= min(1.0, self.max_gradient_norm / max(norm, 1e-12))
        step = self.learning_rate * gradient
        scale, maximum_kl = 1.0, None
        constraint_active = self.policy_constraint_active
        if constraint_active:
            if len(self.state_features) != self.decisions:
                raise RuntimeError("policy constraint requires the complete episode history")
            for _ in range(21):
                maximum_kl = self._maximum_kl(self.weights + scale * step)
                if math.isfinite(maximum_kl) and maximum_kl <= self.max_policy_kl:
                    break
                scale *= 0.5
            else:
                scale, maximum_kl = 0.0, 0.0
        applied_step = scale * step if scale else np.zeros_like(step)
        self.weights += applied_step
        self.baseline += self.baseline_rate * advantage
        self.updates += 1
        metrics = dict(advantage=advantage, policy_loss=-advantage * self.log_probability,
                       policy_entropy=self.entropy_sum / self.decisions, gradient_norm=norm,
                       entropy_bonus=entropy_bonus, update_scale=scale,
                       weight_step_norm=float(np.linalg.norm(applied_step)),
                       policy_constraint_active=constraint_active)
        if maximum_kl is not None:
            metrics["max_policy_kl"] = maximum_kl
        self.reset()
        return metrics
