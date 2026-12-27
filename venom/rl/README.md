# Reinforcement learning

Task: walk forward at 0.08 m/s on flat ground without falling.

```shell
pip install -e ".[rl]"
python -m venom.rl.evaluate stand                 # baselines: stand, random
python -m venom.rl.train ppo_joints --steps 2000000
python -m venom.rl.evaluate ppo_joints --video walk.mp4
```

Training saves a copy every 100,000 steps in `runs/<experiment>/checkpoints/`. To try one:
`python -m venom.rl.evaluate ppo_joints --model runs/ppo_joints/checkpoints/model_500000_steps.zip`

Progress in TensorBoard: `tensorboard --logdir runs`, then open <http://localhost:6006>.
Repeating a run into the same folder mixes its curves and replaces its model; give it a new `--out`.

| To change | Edit |
|---|---|
| Which combinations exist | `configs.py` |
| What the 12 actions mean | `actions.py` |
| What the policy sees | `observations.py` |
| What it is rewarded for | `rewards.py` |
| Hand-written policies | `policies.py` |

Compare experiments by distance and falls, not reward: different reward functions are on different scales.
