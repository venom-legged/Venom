# RL experiments

What we have tried, what came out, and what to try next. How to train and evaluate:
[venom/rl/README.md](../venom/rl/README.md). Everything here is **simulation only**; no policy has
run on the robot.

Read the numbers with care: each configuration was trained once, with one seed. Treat small
differences as noise.

**Scope:** there is no hardware at present, so all experiments are in sim.

For every new run: change one thing, compare on distance, turn, sideways drift, falls, clipped
servo commands, foot sliding and torque (not reward), and watch the video.

## Main findings

- One policy walks on flat, sloped and rough ground without falling ([results](#results-all-terrains-ppo_general)).
  Specialists still beat it on some of them.
- Results vary widely between seeds: power by 1.6x, learning speed by 2.5x ([A](#a-how-much-does-a-single-run-tell-us)).
- A flat-trained policy barely uses roll and pitch; training on mixed ground makes it use them
  ([B](#b-what-is-the-policy-using)).
- The clock, cos and previous actions are not needed to walk. With the `step` reward they seemed to
  be, because those runs never found walking ([C](#c-what-does-it-need-in-order-to-learn)).
- Rewards get exploited: rocking in place, dragging feet, flat-out servos ([lessons](#lessons-learned)).

What to run next: [ideas](#ideas-to-run-next). How to run it: [venom/rl/README.md](../venom/rl/README.md).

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

## Results: understanding the policies

Measured with [venom/rl/study.py](../venom/rl/study.py), without exploration noise:
`python -m venom.rl.study ablate | gait ppo_fast | clock ppo_fast | compare <names>`.
The terrain tables: `study terrains <names>` and `study harder <names>`.

### A. How much does a single run tell us?

`ppo_fast` trained 5 times, only the seed changed (seed 0 is the original).

| Seed | Distance (cm) | Turned (deg) | Sideways (cm) | Slid (cm) | Tilt (deg) | RMS torque (N·m) | At limit | Power (W) | Reached 1 m at |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 152 | 0.4 | 1.2 | 33 | 3.0 | 0.34 | 2.4% | 2.8 | 0.52M |
| 1 | 152 | 3.6 | 3.2 | 34 | 4.0 | 0.40 | 5.9% | 4.2 | 0.38M |
| 2 | 151 | 2.0 | 6.6 | 36 | 3.0 | 0.39 | 3.5% | 3.3 | 0.21M |
| 3 | 152 | 1.3 | 2.7 | 36 | 2.7 | 0.43 | 5.1% | 4.6 | 0.20M |
| 4 | 151 | 5.9 | 13 | 34 | 2.3 | 0.41 | 5.0% | 3.9 | 0.31M |

- Distance and foot sliding repeat closely. Distance is pinned by the 15 cm/s target.
- **Power varies 2.8-4.6 W, sideways drift 1-13 cm, learning speed by 2.5x, from the seed alone.**
- So some differences reported above are not evidence: `ppo_general` using more torque and power
  than `ppo_fast`, and drifting more, is within or close to this spread. Seed 0, the usual
  reference, happens to be the most efficient.

### B. What is the policy using?

One input blanked at a time in all stacked frames. 10 s distance in cm.

| Input blanked | `ppo_fast` flat | rough | incline | rough incline | `ppo_general` flat | rough | incline | rough incline |
|---|---|---|---|---|---|---|---|---|
| nothing | 152 | 98 | 132 | 126 | 156 | 155 | 155 | 149 |
| roll and pitch | 139 | 83 | 132 | 130 | 92 | 87 | 91 | 96 |
| yaw | 144 | 103 | 127 | 102 | 152 | 145 | 158 | 151 |
| all IMU | 122 | 91 | 115 | 111 | 62 | 56 | 59 | 60 |
| previous actions (zero) | 94 | 66 | 79 | 80 | 21 | 24 | 23 | 22 |
| clock (frozen) | 49 | 23 | 41 | 40 | 115 | 108 | 119 | 121 |

The rough and sloped grounds are one layout each. No falls in any case.

- **`ppo_fast` hardly uses roll and pitch.** Across all 5 seeds on flat ground, blanking them costs
  only 9-13 cm.
- **`ppo_general` does use them:** it loses about 40% without them. Mixed terrain taught it to
  react to tilt.
- **Yaw is what holds the heading.** Without it distance barely changes, but the robot turns
  (21 deg for `ppo_fast`, 33 deg for `ppo_general`, flat ground).
- **How much a policy leans on the clock or the previous actions depends on the seed.** `ppo_fast`
  on flat, by seed: clock frozen 49, 6, 170, 117, 6 cm; previous actions zero 94, 112, 49, 16, 47 cm.
- A blanked input is something the policy never saw, so a large drop can mean confusion rather
  than need. C tests need properly.

### C. What does it need in order to learn?

Each is `ppo_fast` (`step` reward) with one change, 3M steps, **one seed each**.

| Run | Input per frame x frames | Distance (cm) | Reached 1 m at |
|---|---|---|---|
| `ppo_fast` (5 seeds) | 17 x 3 | 151-152 | 0.20-0.52M |
| `ppo_fast_history1` | 17 x 1 | 147 | 0.38M |
| `ppo_fast_history10` | 17 x 10 | 151 | 0.20M |
| `ppo_fast_no_clock` | 15 x 3 | 5 | never |
| `ppo_fast_sine` (no cos) | 16 x 3 | 8 | never |
| `ppo_fast_sine_history1` | 16 x 1 | 2 | never |
| `ppo_fast_no_actions` | 5 x 3 | 3 | never |

- **History makes no measurable difference:** 1, 3 and 10 frames are all within the seed spread.
- **Four runs stood still**, so they were run again with the `forward` reward, which pays from the
  first cm/s (one seed each):

| Run (`forward` reward) | Distance (cm) | Sideways (cm) | Power (W) | Step-time variation | Reached 1 m at |
|---|---|---|---|---|---|
| `ppo_forward` (control) | 157 | 2 | 4.4 | 36% | 0.16M |
| `ppo_forward_no_clock` | 155 | 1 | 4.9 | 5% | 0.16M |
| `ppo_forward_sine` | 160 | 7 | 5.1 | 4% | 0.16M |
| `ppo_forward_sine_history1` | 154 | 9 | 5.2 | 6% | 0.29M |
| `ppo_forward_no_actions` | 158 | 5 | 2.6 | 43% | 0.39M |

- **All four walk.** The failures above were the reward, not the missing input. The clock, cos and
  the previous actions are each not needed to walk at 15 cm/s on flat ground.
- Sine only with 1 frame also walks, though sin alone does not fix the clock phase.
- The no-clock and sine-only policies stepped much more evenly (4-6% against 36-43%). One seed
  each; worth repeating before believing it.
- Dropping inputs may slow learning (sine with 1 frame, no previous actions), but the gap is within
  the 2.5x spread between seeds.

### F. How does a gait appear?

`ppo_fast`, every saved checkpoint, 3 episodes each.

| Steps | 100-400k | 500k | 600k | 800k | 1.4M | 2.0M | 3.0M |
|---|---|---|---|---|---|---|---|
| Distance (cm) | 1-3 | 92 | 137 | 153 | 155 | 151 | 152 |
| Feet slid (cm) | 3-21 | 106 | 112 | 108 | 70 | 49 | 32 |
| RMS torque (N·m) | 0.30-0.37 | 0.51 | 0.53 | 0.56 | 0.47 | 0.48 | 0.35 |

- Walking appears suddenly, between 400k and 500k steps, and is at full speed by 800k.
- The other 2M steps tidy it: sliding falls by two thirds and torque by a third.
- Before it walks, one foot is held in the air the whole time.
- This is one seed; others start walking 2.5x earlier.

### Clock speed

The trained `ppo_fast` with a different clock cycle, no retraining.

| Cycle (s) | 2.0 | 1.5 | 1.2 | 1.0 (trained) | 0.8 | 0.65 | 0.5 |
|---|---|---|---|---|---|---|---|
| Distance in 10 s (cm) | 77 | 103 | 129 | 152 | 185 | 210 | 242 |
| Sideways (cm) | 2 | 1 | 1 | 1 | 1 | 20 | 41 |
| At the servo's limit | 0.8% | 1.2% | 1.8% | 2.4% | 3.6% | 4.4% | 8.5% |
| Power (W) | 1.2 | 1.7 | 2.2 | 2.8 | 3.8 | 4.9 | 6.5 |

The clock works as a speed control from about 0.8 to 2 s. No falls.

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

### One run is not a result (2026-12-28)

Five seeds of one configuration differed by 1.6x in power and 2.5x in learning speed, and relied on
the clock to completely different degrees. Run several seeds before comparing anything but large
effects, and do not explain a behaviour from one trained policy.

### A reward that is flat at the start looks like a missing input (2026-12-28)

With the `step` reward, removing the clock, cos or previous actions gave a policy that stood still,
which looked like proof the input was needed. With `forward` all of them walked. The bell curve
scores standing 0.02 and 1 cm/s barely more, so whether a run finds walking depends on luck in
exploration. Use `forward` for new experiments, and before concluding something cannot be learned,
check that the reward leads there.

### A flat-trained policy was barely balancing

`ppo_fast` walks almost as well with roll and pitch blanked. Coping with rough ground did not mean
it was reacting to it. Training on varied ground (`ppo_general`) did make the tilt input matter.

### Other loopholes and limits

- Speed measured over one step could be earned by shaking in place, hence the 0.5 s average.
  That stopped fast jitter but not the slower rocking above.
- Removing the speed target (`ppo_no_speed_limit`) gave 79 cm/s in sim with the servos at their
  torque limit 58% of the time. The sim allows that indefinitely; real servos would not. Check
  torque use, not only distance.

## Clock vs no clock, sine vs sine and cosine

- **The clock is not needed** to walk: without it, `forward` reaches 155 cm, the same as with it.
- **Cos is not needed** either.
- With the `step` reward both looked essential, because those runs never found walking.
- A clock still gives something the others do not: changing its cycle sets the speed (table above).
- Not yet known: whether the clock matters on rough ground and slopes.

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
| No clock on rough ground and slopes | Whether the clock matters once the ground varies |
| Steps and stairs | Where blind walking stops working |
| Several seeds of the key comparisons (`ppo_general` against `ppo_slope`) | Which differences are real |
| Target speed of 20-25 cm/s | Where walking stops keeping up |
| Full servo range with the action scale fixed | Whether the 17 deg limit costs better gaits |
| SAC against PPO (`sac_joints`) | Whether an off-policy method needs fewer steps |
| Speed up the open-loop gaits: shorter delays, same gait | A fair speed comparison with the policies (today the gaits are timed for the real robot, not for speed) |
