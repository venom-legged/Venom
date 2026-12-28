"""The RL environment: every experiment's environment steps, and a seed repeats an episode."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")
from venom.rl import course as courses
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


def test_full_range_holds_a_pose_that_would_collide():
    env = VenomWalkEnv(action="full", reward="step")
    env.step(np.zeros(12))
    assert env.new_collisions == 0              # standing is fine
    env.step(np.random.default_rng(0).choice([-1.0, 1.0], 12))   # every joint to an end of its travel
    assert env.new_collisions == 1
    assert np.abs(env.action_type.sent - env.action_type.stand).max() == 0


def test_servo_writes_take_time():
    env = VenomWalkEnv(write_ms=12.0)
    env.reset(seed=0)
    start = env.world.d.time
    env.step(np.zeros(12))
    assert env.world.d.time - start == pytest.approx(0.144, abs=1e-6)     # 12 writes, one after another
    assert env.max_steps == 69                                            # still 10 s


def test_rough_ground_changes_between_episodes():
    env = VenomWalkEnv(rough=(0.05, 0.03))
    seen = set()
    for seed in range(4):
        env.reset(seed=seed)
        seen.add(env.world.m.hfield_data.tobytes())
    assert len(seen) > 1


def test_slope_raises_the_ground_ahead():
    env = VenomWalkEnv(slope=(15.0, 15.0))
    env.reset(seed=0)
    m = env.world.m
    row = m.hfield_data[:m.hfield_ncol[0]] * m.hfield_size[0, 2]
    x = -0.5 + np.linspace(0, 6, m.hfield_ncol[0])
    assert np.interp(1.35, x, row) == pytest.approx(np.tan(np.radians(15)), abs=0.01)    # 1 m up the hill
    assert np.interp(0.0, x, row) == pytest.approx(0.0, abs=0.01)


def test_rocking_does_not_pay():
    env = VenomWalkEnv(reward="effort", target_speed=0.15)
    env.reset(seed=0)
    env.step(np.zeros(12))
    def speed(v):
        env.vx = v
        return env.reward_fn(env)["speed"]
    assert 0.8 * speed(0.05) + 0.2 * speed(-0.20) < 0          # slowly forward, quickly back: net nowhere
    assert speed(0.30) > speed(0.15) > speed(0.0) == 0.0


def test_every_course_starts_standing_on_the_ground():
    for kind in courses.KINDS:
        env = VenomWalkEnv(course=(kind, 3))
        env.reset(seed=0)
        for _ in range(25):
            _, _, fell, _, _ = env.step(np.zeros(12))
        assert not fell and 0.10 < env.clearance < 0.20, kind
        ahead = env.course.height(2.0, 0.0) - courses.BASE
        if kind.endswith("decline"):
            assert ahead < -0.05, kind
        if kind.endswith("incline"):
            assert ahead > 0.05, kind
