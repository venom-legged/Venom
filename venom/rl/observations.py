"""Observations: one frame of what the real robot could know.  The env stacks frames.

To add one: write a function of the env returning a 1-D array, and register it in OBSERVATIONS."""
import math
import numpy as np


def _imu(env):
    yaw, pitch, roll = env.world.imu_read()         # deg
    turned = (yaw - env.yaw0 + 180) % 360 - 180
    return [math.radians(roll), math.radians(pitch), math.radians(turned)]


def with_clock(env):
    """roll, pitch, yaw since start, previous action, sin / cos of the clock: 17 numbers."""
    phase = 2 * math.pi * env.t / env.clock_period
    return np.concatenate([_imu(env), env.last_action, [math.sin(phase), math.cos(phase)]])


def no_clock(env):
    """The same without the clock: 15 numbers."""
    return np.concatenate([_imu(env), env.last_action])


def sine_only(env):
    """with_clock without the cos input: 16 numbers."""
    return with_clock(env)[:-1]


def no_actions(env):
    """with_clock without the previous action: 5 numbers."""
    return np.concatenate([_imu(env), with_clock(env)[-2:]])


def imu_only(env):
    """roll, pitch, yaw since start: 3 numbers, no clock and no previous action."""
    return np.array(_imu(env))


OBSERVATIONS = {"imu": imu_only, "clock": with_clock, "no_clock": no_clock, "sine_only": sine_only, "no_actions": no_actions}
