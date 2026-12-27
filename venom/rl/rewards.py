"""Rewards: a function of the env returning {term name: value}; the reward is their sum.
They may read the simulator's true state, which the policy never sees.

To add one: write the function and register it in REWARDS."""
import math

TARGET_SPEED = 0.08     # m/s
SPEED_WIDTH = 0.04      # m/s


def simple(env):
    """Walk forward and stay upright: the fewest terms that can show learning."""
    return {"speed": math.exp(-((env.vx - TARGET_SPEED) / SPEED_WIDTH) ** 2),
            "alive": 0.2,
            "tilt": -2.0 * env.tilt ** 2,
            "jerk": -0.02 * float(((env.last_action - env.prev_action) ** 2).sum())}


def stable(env):
    """simple plus terms for a steady body."""
    terms = simple(env)
    terms.update(drift=-20.0 * env.vy ** 2,
                 turn=-0.2 * env.yaw_rate ** 2,
                 height=-100.0 * (env.z - env.z0) ** 2,
                 bounce=-10.0 * env.vz ** 2,
                 wobble=-0.05 * env.tilt_rate_sq)
    return terms


def straight(env):
    """simple plus terms against curving: a slow turn barely changes the turn rate, so the
    penalty is on how far the heading has moved since the start."""
    terms = simple(env)
    terms.update(heading=-0.5 * env.yaw ** 2,       # 10 deg: -0.015, 50 deg: -0.38
                 drift=-20.0 * env.vy ** 2,         # sideways at 2 cm/s: -0.008
                 clamps=-0.05 * env.new_clamps)     # per servo command past its travel
    return terms


REWARDS = {"simple": simple, "stable": stable, "straight": straight}
