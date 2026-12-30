from __future__ import annotations

from typing import List

import numpy as np


class InputEncoder:
    """Simple integer-to-population encoding for early task representations."""

    @staticmethod
    def encode_value(value: int, width: int = 8) -> np.ndarray:
        if width <= 0:
            raise ValueError("width must be positive")
        vector = np.zeros(width, dtype=float)
        index = max(0, min(width - 1, int(value) % width))
        vector[index] = 1.0
        return vector

    @staticmethod
    def encode_observation(observation, width: int) -> np.ndarray:
        """Encode signed features in separate positive/negative channels."""
        values = np.asarray(observation, dtype=float)
        if values.shape != (width,) or not np.isfinite(values).all():
            raise ValueError(f"observation must contain {width} finite features")
        if np.any(np.abs(values) > 1):
            raise ValueError("observation features must be within [-1, 1]")
        return np.concatenate((np.maximum(values, 0), np.maximum(-values, 0)))


class ActionDecoder:
    """Pick the highest activation action from a probability-like vector."""

    @staticmethod
    def decode(scores: np.ndarray, actions: List[str]) -> str:
        scores = np.asarray(scores, dtype=float)
        if not actions or scores.shape != (len(actions),) or not np.isfinite(scores).all():
            raise ValueError("scores and actions must have same length")
        return actions[int(np.argmax(scores))]


__all__ = ["InputEncoder", "ActionDecoder"]
