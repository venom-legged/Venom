"""Every policy has one method, act(observation) -> 12 numbers in [-1, 1], so a hand-written
one and a trained one are evaluated the same way."""
import os
import numpy as np


class Stand:
    """Zero action: hold the standing pose.  The floor any trained policy must beat."""
    def act(self, observation):
        return np.zeros(12)


class Random:
    """Uniform noise: what an untrained policy roughly does."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, observation):
        return self.rng.uniform(-1, 1, 12)


class Trained:
    """A saved Stable-Baselines3 model, without exploration noise."""
    def __init__(self, path, algorithm):
        import stable_baselines3 as sb3
        if not os.path.exists(path):
            raise SystemExit(f"no model at {path}: train it with `python -m venom.rl.train <experiment>`")
        self.model = getattr(sb3, algorithm).load(path, device="cpu")

    def act(self, observation):
        return self.model.predict(observation, deterministic=True)[0]


BASELINES = {"stand": Stand, "random": Random}
