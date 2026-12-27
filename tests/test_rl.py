"""The RL environment: every experiment's environment steps, and a seed repeats an episode."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")
from venom.rl.configs import EXPERIMENTS
from venom.rl.env import VenomWalkEnv


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_environment_steps_and_repeats(name):
    env = VenomWalkEnv(**EXPERIMENTS[name]["env"])
    action = np.linspace(-0.5, 0.5, 12)

    def episode():
        env.reset(seed=1)
        return np.array([env.step(action)[0] for _ in range(10)])

    first = episode()
    assert env.observation_space.shape == first[0].shape
    assert np.array_equal(first, episode())
