# Reinforcement learning

Policies that walk the MuJoCo twin in one direction, trained with PPO. Simulation only.
What was tried and what came out: [docs/rl-experiments.md](../../docs/rl-experiments.md).

## Use

```shell
pip install -e ".[rl]"

python -m venom.rl.train ppo_forward --steps 3000000       # about 8 minutes on a 10-core Mac
python -m venom.rl.evaluate ppo_forward --video walk.mp4
python -m venom.rl.evaluate stand                          # baselines: stand, random
tensorboard --logdir runs                                  # then open http://localhost:6006
```

Training writes `runs/<experiment>/`: the model, TensorBoard logs and a checkpoint every 100,000
steps. It will not replace an existing model; give a new `--out`, or `--overwrite`. To run a
checkpoint: `evaluate <experiment> --model runs/<experiment>/checkpoints/model_500000_steps.zip`.

## Measure

```shell
python -m venom.rl.study compare ppo_fast ppo_forward      # gait, torque and power side by side
python -m venom.rl.study terrains ppo_general ppo_slope    # every kind of course
python -m venom.rl.study harder ppo_general                # steeper and bumpier than training
python -m venom.rl.study ablate                            # blank one input at a time
python -m venom.rl.study clock ppo_fast                    # change the clock's cycle time
python -m venom.rl.study gait ppo_fast                     # how the gait appeared, by checkpoint
```

Compare by distance, falls and these measures, not reward: reward functions differ in scale.
Results vary a lot between seeds, so train several before believing a small difference.

## Files

| File | What is in it |
|---|---|
| `configs.py` | the experiments, by name |
| `env.py` | the episode loop: action, physics, observation, reward, fall |
| `actions.py` | what the 12 numbers from the policy mean |
| `observations.py` | what the policy sees |
| `rewards.py` | what it is rewarded for |
| `ground.py` | the kinds of ground: flat, rough, slope, courses |
| `course.py` | the height profiles of the courses |
| `terrain.py` | writing height fields into the MuJoCo model |
| `collision.py` | keeps the full-range action from folding the robot into itself |
| `policies.py` | trained and hand-written policies behind one `act()` |
| `train.py`, `evaluate.py`, `study.py` | the command-line tools |

To add an experiment, add an entry to `configs.py`. `tests/test_rl.py` steps every one of them.
