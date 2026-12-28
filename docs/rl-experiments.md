# RL experiments

What we have tried, what came out, and what to try next. How to train and evaluate:
[venom/rl/README.md](../venom/rl/README.md). Everything here is **simulation only**; no policy has
run on the robot.

Read the numbers with care: each configuration was trained once, with one seed. Treat small
differences as noise.

**Scope:** there is no hardware at present, so all experiments are in sim.

For every new run: change one thing, compare on distance, turn, sideways drift, falls, clipped
servo commands, foot sliding and torque (not reward), and watch the video.

## TODO

Focus: understanding what the policies do and why. PPO only. In this order.

### [ ] B. What is the policy using? (no retraining, minutes)

**Question:** does the policy react to its sensors, or mostly replay a rhythm from the clock?

- Take `ppo_fast` (flat and rough ground) and `ppo_general` (mixed courses).
- Blank one input at a time in all 3 frames: roll and pitch, yaw, the previous actions, the clock
  (frozen). Each frame is: roll, pitch, yaw, 12 previous actions, sin, cos.
- Roll, pitch and yaw blanked means reading zero. For the previous actions, also try their average
  over a normal episode, since all zeros is something the policy rarely saw.
- Measure distance, turn, sideways drift and falls, 5 episodes each, against nothing blanked.

**Guess (not tested):** `ppo_fast` on flat ground hardly uses roll and pitch.

### [ ] A. How much does a single run tell us? (under an hour)

**Question:** how much do results change with the seed alone?

- Train `ppo_fast` with seeds 1-4, 3M steps, one after another (`--seed 1 --out runs/ppo_fast_seed1`).
  The existing run is seed 0.
- Report the mean and spread of distance, turn, sideways drift, torque and foot sliding.
- A difference smaller than this spread, in C or in the results below, is not evidence.

### [ ] C. What does it need in order to learn? (retraining, 3M steps each)

Each is `ppo_fast` with one change. Compare final walking and how fast the reward rises.

| Run | Change | Needs |
|---|---|---|
| No clock | `observation="no_clock"` | a config entry |
| 1 frame of history | `history=1` | a config entry |
| 10 frames of history | `history=10` | a config entry |
| No previous actions | drop the 12 actions from the input | a new observation |

See also section 1 below (clock, and sine only against sine and cosine).

### [ ] F. How does a gait appear? (no retraining)

**Question:** what does the policy learn first on the way from flailing to walking?

- Use the checkpoints saved every 100k steps (`runs/<experiment>/checkpoints/`), starting with
  `ppo_fast`.
- For each one, measure distance, falls, foot sliding, time each foot is off the ground and body
  tilt, without exploration noise.
- Plot them against training steps, and make one video that steps through the checkpoints, with a
  foot-contact chart showing which feet are down when.
- Look for: the order in which staying up, moving forward, lifting feet and going straight appear,
  and whether the gait changes gradually or switches suddenly.

The first 100k steps may hold much of the change; if so, retrain with more frequent checkpoints
(`--checkpoint-every`).

## Common setup

| | |
|---|---|
| Simulator | MuJoCo model in `venom/sim`; the robot code runs unmodified on top of it |
| Algorithm | PPO (Stable-Baselines3), 8 parallel environments, CPU |
| Network | two layers of 64 (`ppo_general`: 128) |
| PPO settings | 1024 steps per environment per update, batch 256, gamma 0.99, exploration std about 0.4 at the start |
| Control rate, episode | 50 Hz, 10 s (500 steps) |
| Observation | 3 stacked frames of: roll, pitch, yaw since start, the 12 previous actions, sin and cos of a 1 s clock |
| Action | 12 joint offsets from the standing pose, up to 17 deg (`full`: the whole servo range) |
| Fall | lean over 45 deg, or body below half its standing height |

The policy cannot see the ground, its speed or where its feet touch.

**Sim assumptions (decided 2026-12-28):** AX-12A servos, all 12 written together (parallel), 50 Hz.

- This is `write_ms=0`, the default.
- The IMU is modelled: 80 Hz, 25 ms lag, noise (0.15 deg pitch and roll, 0.3 deg yaw), 0.3 deg
  bias, yaw drift about 1 deg per square-root minute.
- Only the feet and base plate collide. Lower legs pass through bumps.
- The servo delay, speed under load and IMU figures are assumptions, not measurements.

## Rewards

Summed every control step. Each builds on the one above.

| Reward | Terms |
|---|---|
| `simple` | speed (bell curve around the target), alive +0.2, tilt beyond the free lean, jerk |
| `straight` | + heading, sideways drift, clipped servo commands |
| `step` | + foot slip, blocked self-collisions |
| `no_speed_limit` | `step`, with speed reward = speed / target, no peak |
| `forward` | `step`, with speed / target below the target (backwards is negative), bell curve above |
| `effort` | `step`, with speed reward log2(1 + speed / target), and a torque penalty above 0.5 N·m |

Exact weights and comments: [venom/rl/rewards.py](../venom/rl/rewards.py). An earlier `stable`
reward (height, bounce, wobble, turn) was removed after `straight` did better on everything measured.

## Configurations

| Experiment | Reward | Target (cm/s) | Ground | Actions | Free lean | Steps |
|---|---|---|---|---|---|---|
| `ppo_joints` | simple | 8 | flat | ±17 deg | 0 | 2M |
| `ppo_no_clock` | simple, no clock input | 8 | flat | ±17 deg | 0 | 2M |
| `ppo_straight` | straight | 8 | flat | ±17 deg | 0 | 3M |
| `ppo_step` | step | 8 | flat | ±17 deg | 0 | 3M |
| `ppo_fast` | step | 15 | flat | ±17 deg | 0 | 3M |
| `ppo_full` | step | 8 | flat | full range | 10 deg | 3M |
| `ppo_no_speed_limit` | no_speed_limit | none | flat | full range | 10 deg | 3M |
| `ppo_real` | step, 12 ms per servo write | 8 | flat | ±17 deg | 0 | stopped at 0.3M |
| `ppo_rough` | forward | 15 | gravel to 5 cm, blocks to 3 cm | ±17 deg | 10 deg | 4M |
| `ppo_slope` | forward | 15 | uphill 0-20 deg | ±17 deg | 20 deg | 4M |
| `ppo_slope_effort` | effort | none | uphill 0-30 deg | ±17 deg | 35 deg | 4M |
| `ppo_general` | forward | 15 | mixed courses (below) | ±17 deg | 10 deg | 10M |

`ppo_feet` (foot-position actions) and `sac_joints` are defined but have not been trained.

## Results: flat ground

5 episodes of 10 s each, re-run on the current code.

| Experiment | Distance (cm) | Turned (deg) | Sideways (cm) | Clipped commands | Falls |
|---|---|---|---|---|---|
| `ppo_joints` | 65 | 51 | 18 | 65 | 0 |
| `ppo_no_clock` | 65 | 1 | 28 | 12 | 0 |
| `ppo_straight` | 73 | 2.5 | 0.1 | 0 | 0 |
| `ppo_step` | 81 | 0.1 | 0.4 | 0 | 0 |
| `ppo_fast` | 152 | 0.1 | 1.2 | 0 | 0 |
| `ppo_full` | 74 | 2.1 | 18 | 0 | 0 |
| `ppo_no_speed_limit` | 789 | 8 | 30 | 200 | 0 |

**Against the hand-written gaits** (measured 2026-12-27 in the same sim):

| | Creep | Trot | `ppo_straight` | `ppo_step` |
|---|---|---|---|---|
| Forward, 10 s (cm) | 23 | 77 | 73 | 81 |
| Sideways (cm) | 0.7 | 7.7 | 0.1 | 0.4 |
| Time off ground, per leg | 15% at least | 13-37% | 0-38% | 25-49% |
| Feet sliding, all four (cm) | 74 | 164 | 175 | 25 |

**What each step taught us**

- A first policy walked after 2M steps (about 3 minutes), with no gait code to copy.
- `straight`: what is not penalised happens. The heading and drift terms removed the curving.
- `straight` dragged one leg, which the distance numbers did not show. The slip term (`step`) cut
  sliding by about 85% and got all four feet lifting.
- `ppo_full` was no better than `ppo_step` at 8 cm/s. Two things changed at once, and exploration
  had nearly stopped by the end (probably the 180 deg action scale), so this does not show that
  the full range is worse.
- Torque on flat ground:

| | RMS torque (N·m) | At the servo's limit | Power (W) |
|---|---|---|---|
| `ppo_step` | 0.44 | 1% | 2.3 |
| `ppo_fast` | 0.34 | 2% | 2.8 |
| `ppo_no_speed_limit` | 0.79 | 58% | 20.3 |

**Servo write time.** Trained with instant writes and run with 12 ms writes, `ppo_step` went
80 -> 67 cm and `ppo_fast` 152 -> 51 cm. `ppo_real`, which trains with them, was not finished.

## Results: rough ground

10 s distance in cm. No falls.

| | Flat | Gravel 3 / 4 / 5 cm | Blocks 2 / 3 / 4 cm |
|---|---|---|---|
| `ppo_fast` (never saw rough ground) | 152 | - / 120 / 100 | - / 73 / - |
| `ppo_rough` | 140 | 145 / 142 / 132 | 146 / 123 / 92 |

The flat-trained policy already coped with a fair amount. Training on rough ground bought about
20-50 cm on the harder cases and cost about 12 cm on flat.

## Results: slopes (uphill)

10 s distance in cm.

| Angle (deg) | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 |
|---|---|---|---|---|---|---|---|---|
| `ppo_fast` | 152 | 128 | 113 | 96 | 75 | 44 | 37 | 23 |
| `ppo_rough` | 149 | 136 | 114 | 99 | 77 | 56 | - | - |
| `ppo_slope` | 155 | 164 | 162 | 158 | 153 | 128 | 53 | 29 |

| Angle (deg) | 0 | 10 | 20 | 25 | 30 | 35 |
|---|---|---|---|---|---|---|
| `ppo_slope_effort` | 155 | 113 | 47 | 21 | 18 | 12 |

`ppo_slope_effort` failed. Its first attempt stood still; with the reward changed it walked, but
climbed far worse than `ppo_slope`. Training did not find the better behaviour. Not tried:
starting it from `ppo_slope`'s weights.

## Results: all terrains (`ppo_general`)

Courses ([venom/rl/course.py](../venom/rl/course.py)): flat, incline, decline, curved incline,
curved decline, hills, rough, rough incline, rough decline; one kind per episode, walking one way.
Slopes to 20 deg, rough slopes to 15 deg, bumps to 4 cm, blocks to 3 cm.

10 s distance in cm, 5 layouts per kind not seen in training. No falls.

| Terrain | `ppo_general` | `ppo_slope` | `ppo_rough` | `ppo_fast` |
|---|---|---|---|---|
| flat | 157 | 155 | 150 | 152 |
| incline | 153 | 160 | 114 | 110 |
| decline | 156 | 152 | 158 | 139 |
| curved incline | 154 | 161 | 119 | 116 |
| curved decline | 156 | 151 | 157 | 142 |
| hills | 155 | 156 | 139 | 132 |
| rough | 152 | 152 | 146 | 123 |
| rough incline | 149 | 158 | 118 | 107 |
| rough decline | 153 | 145 | 146 | 136 |

`ppo_slope` does about as well although it only saw smooth uphill. This test cannot separate them:
the reward targets 15 cm/s, and both reach it everywhere.

Torque, on the incline and rough courses: `ppo_general` 4.5-5.5 W and at the servo limit 6-9% of
the time; `ppo_fast` 3 W and 2-4%; `ppo_slope` 5-6 W and 7-12%.

### Harder than training

Fixed worst-case angles and bump heights, past what `ppo_general` trained on:

| Level | Smooth slopes (deg) | Rough slopes (deg) | Bumps / blocks (cm) |
|---|---|---|---|
| training maximum | 20 | 15 | 4 / 3 |
| harder | 25 | 20 | 5 / 4 |
| hardest | 30 | 25 | 6 / 5 |

10 s distance in cm, mean of 6 runs. No falls in any run.

**Harder**

| Terrain | `ppo_general` | `ppo_slope` | `ppo_rough` | `ppo_fast` |
|---|---|---|---|---|
| incline | 99 | 127 | 66 | 57 |
| decline | 169 | 96 | 157 | 105 |
| curved incline | 131 | 152 | 82 | 78 |
| curved decline | 159 | 130 | 158 | 121 |
| hills | 128 | 131 | 102 | 86 |
| rough | 122 | 120 | 132 | 99 |
| rough incline | 98 | 87 | 72 | 54 |
| rough decline | 120 | 101 | 106 | 74 |
| **mean** | **128** | **118** | **109** | **84** |

**Hardest**

| Terrain | `ppo_general` | `ppo_slope` | `ppo_rough` | `ppo_fast` |
|---|---|---|---|---|
| incline | 69 | 59 | 58 | 40 |
| decline | 191 | 88 | 155 | 96 |
| curved incline | 106 | 118 | 69 | 61 |
| curved decline | 167 | 104 | 157 | 108 |
| hills | 113 | 88 | 97 | 74 |
| rough | 98 | 80 | 131 | 73 |
| rough incline | 63 | 57 | 54 | 45 |
| rough decline | 86 | 76 | 90 | 59 |
| **mean** | **112** | **84** | **101** | **69** |

- `ppo_general` has the best mean at both levels. Part of that is downhill, where going past about
  150 cm means overshooting the target speed, which is not better walking.
- Uphill, `ppo_slope` matches or beats it: mean of the three incline courses 122 against 109 cm at
  harder, 78 against 79 cm at hardest.
- On the hardest rough level ground, `ppo_rough` is clearly best (131 against 98 cm).
- Mixed training gave the best average, not the best policy on each terrain. All one seed each.

## Lessons learned

### The policy rocked in place instead of walking (2026-12-28, `ppo_rough`)

**Symptom.** At 2.4M of 4M steps the reward had climbed to 230 and nothing fell, but the robot
covered about 10 cm in 10 s. A trace showed it lunging forward at up to 16 cm/s and back at
15 cm/s, the same on flat ground.

**Cause.** The speed reward was a bell curve around the target, on speed averaged over 0.5 s.
Standing still and going backwards both scored about 0, so each forward lunge paid and the return
cost nothing: 0.35 per step without going anywhere. Rough ground made real walking harder to find.

**Fix.** The `forward` reward: below the target, speed reward = speed / target, so backwards is
negative, rocking cancels out, and the first cm/s already pays. The restarted run covered 1.22 m
per episode at 860k steps.

**Watch for it.**
- Check `walk/distance_m` early. A rising `ep_rew_mean` alone does not show that it walks.
- Distance should match the speed reward. A high speed reward with little distance is a loophole.
- For any reward term, ask what back-and-forth motion earns. It should be nothing.

### Other loopholes and limits

- Speed measured over one step could be earned by shaking in place, hence the 0.5 s average.
  That stopped fast jitter but not the slower rocking above.
- Removing the speed target (`ppo_no_speed_limit`) gave 79 cm/s in sim with the servos at their
  torque limit 58% of the time. The sim allows that indefinitely; real servos would not. Check
  torque use, not only distance.

## 1. Clock vs no clock (speed control and rhythm)

**Questions**

- Is the clock needed for fast walking with the current reward?
- Does it give a steadier, more regular gait?
- Does it work as a speed control, and can a policy without it be commanded some other way?

**What we know** (one training run each, flat ground, sim)

- At 8 cm/s with the `simple` reward, `ppo_no_clock` walked as far as `ppo_joints` (65 cm in 10 s).
  It drifted sideways more and turned less; neither is penalised by that reward.
- Changing the clock cycle of the trained `ppo_fast` policy, without retraining, changes its speed:

| Clock cycle (s) | 2.0 | 1.5 | 1.2 | 1.0 (trained) | 0.8 | 0.65 | 0.5 |
|---|---|---|---|---|---|---|---|
| Speed (cm/s) | 7.6 | 10.3 | 12.9 | 15.2 | 18.6 | 21.1 | 24.9 |

  No falls; up to 8° of turn in 10 s. Tilt and foot sliding were not measured.

**To run**

- `ppo_fast` without the clock (new entry in `venom/rl/configs.py`:
  `ppo_fast` plus `observation="no_clock"`).
- Compare with `ppo_fast`: speed, foot sliding, time each foot is off the ground, body tilt, and
  how regular the steps are (lifts per second per leg, and its variation).
- For the clock policy, repeat the cycle sweep and add tilt and sliding.

**Still missing:** `evaluate` does not report foot sliding, lift timing or tilt.

### 1b. Sine only vs sine and cosine

**Question:** does the policy need cos, or can it work out the clock phase from sin alone?

**Why it might not:** one sin value fits two points in the cycle, but the 3 stacked frames show
whether sin is rising or falling, and the clock has no noise.

**To run**

- A new observation in `venom/rl/observations.py`: `with_clock` without the cos input (16 numbers
  per frame), with an experiment that is `ppo_fast` plus that observation.
- Compare with `ppo_fast` on the measures above, and on how quickly the reward rises in
  TensorBoard, since learning speed is where a difference is most likely to show.
- Optionally also with `history=1`, where sin alone cannot tell the two points apart.

**Expectation (not tested):** little or no difference with 3 frames.

## Ideas to run next

**Test only, no retraining** (cheapest; start here, with `ppo_general`):

| Change one thing | What it would tell us |
|---|---|
| Floor friction | Whether the gait survives a slippery floor (all training used 1.5) |
| Servo delay and write time | How exposed it is to the real timing |
| Weaker or slower servos, extra payload | How much margin there is |
| IMU noise and bias | Whether a worse IMU matters |
| Lower-leg collision switched on | Whether the rough-ground results are flattering |

**Training runs**

| Experiment | What it would tell us |
|---|---|
| Randomise friction, delay, servo strength and mass | A policy that copes when the sim's assumptions are wrong |
| Random shoves | Recovery from pushes |
| Forward, sideways and turn commands as input | A robot that can be steered |
| Longer observation history | Whether it can sense the ground better while blind |
| Torque penalty, starting from `ppo_general` | Less power and servo strain |
| Steps and stairs | Where blind walking stops working |
| Several seeds of one configuration | How much of the differences is luck |
| Target speed of 20-25 cm/s | Where walking stops keeping up |
| Full servo range with the action scale fixed | Whether the 17 deg limit costs better gaits |
| SAC against PPO (`sac_joints`) | Whether an off-policy method needs fewer steps |
