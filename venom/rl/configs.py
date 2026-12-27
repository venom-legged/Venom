"""The experiments, by name.  Add an entry here to explore a new combination.

env:    VenomWalkEnv arguments (action, observation, reward, history, clock_period, ...)
algo:   a Stable-Baselines3 class name
kwargs: passed to it"""

_PPO = dict(n_steps=1024, batch_size=256, gamma=0.99,
            policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.9))    # exploration std about 0.4

EXPERIMENTS = {
    "ppo_joints":   dict(env=dict(action="joints"), algo="PPO", kwargs=_PPO),
    "ppo_feet":     dict(env=dict(action="feet"), algo="PPO", kwargs=_PPO),
    "ppo_no_clock": dict(env=dict(observation="no_clock"), algo="PPO", kwargs=_PPO),
    "ppo_straight": dict(env=dict(reward="straight"), algo="PPO", kwargs=_PPO),
    "ppo_stable":   dict(env=dict(reward="stable"), algo="PPO", kwargs=_PPO),
    "ppo_stable_no_clock": dict(env=dict(observation="no_clock", reward="stable"), algo="PPO", kwargs=_PPO),
    "sac_joints":   dict(env=dict(action="joints"), algo="SAC",
                         kwargs=dict(learning_starts=10_000, policy_kwargs=dict(net_arch=[64, 64]))),
}
