# RL plan

High-level tracker. Results and detail go in [rl-experiments.md](rl-experiments.md).
`[x]` done, `[~]` running, `[ ]` to do. Last updated 2026-12-29.

## Ground rules (second phase)

- Full servo range, no clock. Commands move from the last one at servo speed.
- Standing up from the belly is the first milestone. Walkers start standing, at a varied height and leg spread.
- No target height, no level-body term, no speed target.
- Low is fine, the belly never touches. No self-collision.
- Penalise jerk, not rocking.
- A policy goes on the website only after a replay shows zero self-overlaps.

## 0. First phase (17 deg, clock)

- [x] PPO walkers, reward steps, ablations, terrain, open-loop comparison
- [x] `learning.html` built on these results
- [ ] Commit the website and `site-tools/`

## 1. New setup

- [x] Nudged full-range actions, self-collision rules, belly rule
- [x] Reward ladder, extreme and rocky terrain
- [x] Stand-up shown possible (first version, with a height target)

## 2. Training (started 2026-12-29)

| | Run | Machine | Steps |
|---|---|---|---|
| [x] | Stand-up, no height target (`ppo_stand_rise`) | PC | 2M |
| [~] | Ladder: speed only | Mac | 3M |
| [ ] | Ladder: + straight, + foot slip, + low jerk, straight-line speed | Mac | 3M each |
| [ ] | General terrain | Mac | 10M |
| [ ] | Servo delay, history 1, history 10, no commanded angles | Mac | 3M each |
| [~] | Extreme terrain | PC | 10M |
| [ ] | Extreme rough, extreme slope | PC | 5M each |
| [ ] | Rough, slope | PC | 5M each |

## 3. Check each policy

- [ ] Replay: stands or walks as intended, zero self-overlaps, belly off the ground
- [ ] Note the gaits that appear (feet used, height, rocking)
- [ ] Record holding torque per policy (stall 1.5 N*m). Stand-up: sprawled, one servo at 1.49. Kept as is: it follows from the rewards
- [ ] Rerun any run that found a loophole

## 4. Fair comparison with open loop

- [ ] Speed up the open-loop gaits (shorter delays, same gait)
- [ ] Compare on the same ground: distance, torque, jerk, slip, falls
- [ ] Test on extreme terrain, show where each one fails

## 5. Write up

- [ ] Update `rl-experiments.md` with the new results, keeping the first phase as history
- [ ] Export new replays, update `learning.html` to match the docs, add extreme and rocky terrain
- [ ] Commit and push (ask first)

## Later

- [ ] Random payload at the centre of mass
- [ ] Other ideas: see "Ideas to run next" in [rl-experiments.md](rl-experiments.md)
