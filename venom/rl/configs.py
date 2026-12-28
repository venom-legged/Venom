"""The experiments, by name.  Add an entry here to explore a new combination.

env:    VenomWalkEnv arguments (action, observation, reward, history, clock_period, ...)
algo:   a Stable-Baselines3 class name
kwargs: passed to it"""

_PPO = dict(n_steps=1024, batch_size=256, gamma=0.99,
            policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.9))    # exploration std about 0.4

# "full" actions are 180 deg per unit instead of 17, so the exploration noise is scaled down to the
# same number of degrees (about 7)
_PPO_FULL = dict(_PPO, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-3.25))

EXPERIMENTS = {
    "ppo_joints":   dict(env=dict(action="joints"), algo="PPO", kwargs=_PPO),
    "ppo_feet":     dict(env=dict(action="feet"), algo="PPO", kwargs=_PPO),
    "ppo_no_clock": dict(env=dict(observation="no_clock"), algo="PPO", kwargs=_PPO),
    "ppo_straight": dict(env=dict(reward="straight"), algo="PPO", kwargs=_PPO),
    "ppo_fast": dict(env=dict(reward="step", target_speed=0.15), algo="PPO", kwargs=_PPO),
    "ppo_full": dict(env=dict(action="full", reward="step", free_tilt_deg=10.0), algo="PPO", kwargs=_PPO_FULL),
    # ppo_full with no speed target: compare the two
    "ppo_no_speed_limit": dict(env=dict(action="full", reward="no_speed_limit", free_tilt_deg=10.0), algo="PPO",
                               kwargs=_PPO_FULL),
    # ppo_step with the robot's measured servo write time (July 2019 build: 12 ms each, so 7 Hz).
    # gamma is per step: 0.93 looks as far ahead in seconds as 0.99 does at 50 Hz
    "ppo_real": dict(env=dict(reward="step", write_ms=12.0), algo="PPO", kwargs=dict(_PPO, gamma=0.93)),
    # ppo_fast trained on uneven ground: gravel up to 5 cm and blocks up to 3 cm, new each episode.
    # The body has to lean on it, so 10 deg of tilt is free
    "ppo_rough": dict(env=dict(reward="forward", target_speed=0.15, free_tilt_deg=10.0, rough=(0.05, 0.03)),
                      algo="PPO", kwargs=_PPO),
    # uphill at 0-20 deg, a new angle each episode.  The body pitches with the hill, so 20 deg of
    # tilt is free
    "ppo_slope": dict(env=dict(reward="forward", target_speed=0.15, free_tilt_deg=20.0, slope=(0.0, 20.0)),
                      algo="PPO", kwargs=_PPO),
    # like ppo_slope, but steeper (0-30 deg), with no speed target and a torque penalty
    "ppo_slope_effort": dict(env=dict(reward="effort", target_speed=0.15, free_tilt_deg=35.0, slope=(0.0, 30.0)),
                             algo="PPO", kwargs=_PPO),
    # one policy for all kinds of ground (course.py).  Lean is measured against the ground's slope
    "ppo_general": dict(env=dict(reward="forward", target_speed=0.15, free_tilt_deg=10.0, course="mixed"),
                        algo="PPO", kwargs=dict(_PPO, policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.9))),
    "ppo_step": dict(env=dict(reward="step"), algo="PPO", kwargs=_PPO),
    # what does a policy need in order to learn?  Each is ppo_fast with one change
    **{name: dict(env=dict(reward="step", target_speed=0.15, **change), algo="PPO", kwargs=_PPO) for name, change in {
        "ppo_fast_no_clock": dict(observation="no_clock"),
        "ppo_fast_sine": dict(observation="sine_only"),
        "ppo_fast_history1": dict(history=1),
        "ppo_fast_history10": dict(history=10),
        "ppo_fast_sine_history1": dict(observation="sine_only", history=1),
        "ppo_fast_no_actions": dict(observation="no_actions"),
    }.items()},
    # the four above that never walked, again with the "forward" reward, which pays from the first
    # cm/s (step's bell curve is nearly flat at standstill).  ppo_forward is the control
    **{name: dict(env=dict(reward="forward", target_speed=0.15, **change), algo="PPO", kwargs=_PPO) for name, change in {
        "ppo_forward": {},
        "ppo_forward_no_clock": dict(observation="no_clock"),
        "ppo_forward_sine": dict(observation="sine_only"),
        "ppo_forward_sine_history1": dict(observation="sine_only", history=1),
        "ppo_forward_no_actions": dict(observation="no_actions"),
    }.items()},
    "sac_joints":   dict(env=dict(action="joints"), algo="SAC",
                         kwargs=dict(learning_starts=10_000, policy_kwargs=dict(net_arch=[64, 64]))),
}
