"""The experiments, by name.  Add an entry here to explore a new combination.

env:    VenomWalkEnv arguments (action, observation, reward, history, clock_period, ...)
algo:   a Stable-Baselines3 class name
kwargs: passed to it"""

_PPO = dict(n_steps=1024, batch_size=256, gamma=0.99,
            policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.9))    # exploration std about 0.4

# "full" actions are 180 deg per unit instead of 17, so the exploration noise is scaled down to the
# same number of degrees (about 7)
_PPO_FULL = dict(_PPO, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-3.25))



def _ppo(kwargs=_PPO, **env):
    return dict(env=env, algo="PPO", kwargs=kwargs)


def _variants(reward, changes):
    """The 15 cm/s flat-ground walker with one thing changed per entry."""
    return {name: _ppo(reward=reward, target_speed=0.15, **change) for name, change in changes.items()}


EXPERIMENTS = {
    # first steps: 8 cm/s on flat ground, one more reward idea each time
    "ppo_joints":   _ppo(action="joints"),
    "ppo_feet":     _ppo(action="feet"),
    "ppo_no_clock": _ppo(observation="no_clock"),
    "ppo_straight": _ppo(reward="straight"),
    "ppo_step":     _ppo(reward="step"),

    # faster, and the full servo range.  ppo_full and ppo_no_speed_limit differ in the speed target
    "ppo_fast": _ppo(reward="step", target_speed=0.15),
    "ppo_full": _ppo(_PPO_FULL, action="full", reward="step", free_tilt_deg=10.0),
    "ppo_no_speed_limit": _ppo(_PPO_FULL, action="full", reward="no_speed_limit", free_tilt_deg=10.0),

    # ppo_step with the robot's measured servo write time (July 2019 build: 12 ms each, so 7 Hz).
    # gamma is per step: 0.93 looks as far ahead in seconds as 0.99 does at 50 Hz
    "ppo_real": _ppo(dict(_PPO, gamma=0.93), reward="step", write_ms=12.0),

    # uneven ground.  The body has to lean on it, so some tilt is free
    "ppo_rough": _ppo(reward="forward", target_speed=0.15, free_tilt_deg=10.0, rough=(0.05, 0.03)),
    "ppo_slope": _ppo(reward="forward", target_speed=0.15, free_tilt_deg=20.0, slope=(0.0, 20.0)),
    # steeper, with no speed target and a torque penalty
    "ppo_slope_effort": _ppo(reward="effort", target_speed=0.15, free_tilt_deg=35.0, slope=(0.0, 30.0)),
    # one policy for all kinds of ground (course.py).  Lean is measured against the ground's slope
    "ppo_general": _ppo(dict(_PPO, policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.9)),
                        reward="forward", target_speed=0.15, free_tilt_deg=10.0, course="mixed"),

    # what does a policy need in order to learn?  Each is ppo_fast with one change
    **_variants("step", {
        "ppo_fast_no_clock": dict(observation="no_clock"),
        "ppo_fast_sine": dict(observation="sine_only"),
        "ppo_fast_history1": dict(history=1),
        "ppo_fast_history10": dict(history=10),
        "ppo_fast_sine_history1": dict(observation="sine_only", history=1),
        "ppo_fast_no_actions": dict(observation="no_actions"),
    }),
    # the four above that never walked, again with the "forward" reward, which pays from the first
    # cm/s (step's bell curve is nearly flat at standstill).  ppo_forward is the control
    **_variants("forward", {
        "ppo_forward": {},
        "ppo_forward_no_clock": dict(observation="no_clock"),
        "ppo_forward_sine": dict(observation="sine_only"),
        "ppo_forward_sine_history1": dict(observation="sine_only", history=1),
        "ppo_forward_no_actions": dict(observation="no_actions"),
    }),

    "sac_joints": dict(env=dict(action="joints"), algo="SAC",
                       kwargs=dict(learning_starts=10_000, policy_kwargs=dict(net_arch=[64, 64]))),
}

# The full servo range and no clock.  Commands are nudged from the last one ("nudge": anywhere in the
# servos' travel, at servo speed, never into itself).  ppo_stand_rise is the first milestone, getting
# up from the belly; the walkers start standing, at a random height and leg spread, and their rewards
# (go*) have no speed target and no level-body term.  runs/<name>_nudge.
EXPERIMENTS["ppo_stand_rise"] = _ppo(action="nudge", start="lie", observation="no_clock", reward="stand")


def _nudge(name, kwargs=_PPO, **env):
    env = dict(dict(action="nudge", observation="no_clock", reward="go_smooth"), **env)
    EXPERIMENTS[f"ppo_{name}_nudge"] = _ppo(kwargs, **env)


_BIG = EXPERIMENTS["ppo_general"]["kwargs"]     # the 128 x 128 network
# the reward ladder, on flat ground
_nudge("speed", reward="go")
_nudge("straight", reward="go_straight")
_nudge("step", reward="go_step")
_nudge("smooth")
_nudge("linear", reward="go_linear")
# ppo_smooth with one thing changed
_nudge("real", dict(_PPO, gamma=0.93), write_ms=12.0)
_nudge("history1", history=1)
_nudge("history10", history=10)
_nudge("no_actions", observation="imu")          # without the commanded angles
# uneven ground: the old range, and far beyond it
_nudge("rough", rough=(0.05, 0.03))
_nudge("slope", slope=(0.0, 20.0))
_nudge("general", _BIG, course="mixed")
_nudge("rough_extreme", rough=(0.08, 0.07))
_nudge("slope_extreme", slope=(0.0, 35.0))
_nudge("extreme", _BIG, course="extreme")
