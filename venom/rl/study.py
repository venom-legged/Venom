"""Measurements for understanding what policies do and why:

    python -m venom.rl.study compare ppo_fast ppo_fast_no_clock     # NAME or NAME:path/to/model.zip
    python -m venom.rl.study ablate                                 # blank one input at a time
    python -m venom.rl.study clock ppo_fast                         # other clock cycle times
    python -m venom.rl.study gait ppo_fast                          # through the saved checkpoints

Policies run without exploration noise.  Each command prints a table and writes runs/study/*.json."""
import argparse, json, math, os
import numpy as np
from venom.sim import servo_spec
from .configs import EXPERIMENTS
from .env import DT, VenomWalkEnv
from .policies import Trained

OUT = "runs/study"
COURSE_ENV = dict(reward="forward", target_speed=0.15, free_tilt_deg=10.0)
LEGS = 4


def load(name, path=None):
    return Trained(path or f"runs/{name}/model.zip", EXPERIMENTS[name]["algo"])


def episode(env, policy, seed, edit=None):
    """One episode: how it went, plus feet, tilt and torque sampled every physics step."""
    obs, _ = env.reset(seed=seed)
    world = env.world
    dof = world.m.jnt_dofadr[world.m.actuator_trnid[:, 0]]
    contact, torque, speed, tilt = [], [], [], []
    then, every = world.on_substep, max(int(round(DT / world.dt / 4)), 1)

    def sample():
        then()
        torque.append(np.abs(world.d.actuator_force).copy())
        speed.append(np.abs(world.d.qvel[dof]).copy())
        if len(torque) % every == 0:
            contact.append(env._touching(env._feet()).copy())
    world.on_substep = sample
    slid, done, actions = 0.0, False, []
    while not done:
        action = policy.act(edit(obs) if edit else obs)
        obs, _, fell, timeout, info = env.step(action)
        slid += env.foot_slip * env.period
        tilt.append(math.degrees(env.tilt))
        done = fell or timeout
    world.on_substep = then
    down = np.array(contact)                                    # samples x feet
    step_s = env.t / len(down)
    lifts, periods = [], []
    for leg in range(LEGS):
        # a lift counts if the foot then stays off the ground for at least 40 ms
        need = max(int(0.04 / step_s), 1)
        off = ~down[:, leg]
        starts = [i for i in range(1, len(off) - need) if off[i:i + need].all() and not off[i - 1]]
        lifts.append(len(starts) / env.t)
        periods.extend(np.diff(starts) * step_s)
    torque, speed = np.array(torque), np.array(speed)
    air = 100 * (1 - down.mean(0))
    return dict(distance_cm=100 * info["distance"], turned_deg=abs(math.degrees(env.yaw)), sideways_cm=100 * abs(env.y),
                fell=float(fell), slid_cm=100 * slid, air_min_pct=air.min(), air_max_pct=air.max(),
                lifts_per_s=float(np.mean(lifts)),
                step_variation_pct=100 * float(np.std(periods) / np.mean(periods)) if len(periods) > 1 else float("nan"),
                tilt_deg=float(np.mean(tilt)), torque_rms=float(np.sqrt((torque ** 2).mean())),
                at_limit_pct=100 * float((torque >= 0.98 * servo_spec.torque_limit(speed)).mean()),
                power_w=float((torque * speed).sum(1).mean()))


def measure(env_args, policy, seeds=5, edit=None):
    env = VenomWalkEnv(**env_args)
    runs = [episode(env, policy, s, edit) for s in range(seeds)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def show(rows, keys=("distance_cm", "turned_deg", "sideways_cm", "fell", "slid_cm", "air_min_pct", "air_max_pct",
                     "lifts_per_s", "step_variation_pct", "tilt_deg", "torque_rms", "at_limit_pct", "power_w")):
    print("| run | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for name, r in rows.items():
        print(f"| {name} | " + " | ".join(f"{r[k]:.2f}" if abs(r[k]) < 10 else f"{r[k]:.0f}" for k in keys) + " |",
              flush=True)


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(rows, f, indent=1)


def compare(names):
    rows = {}
    for item in names:
        name, _, path = item.partition(":")
        label = os.path.basename(os.path.dirname(path)) if path else name
        rows[label] = measure(EXPERIMENTS[name]["env"], load(name, path or None))
        show({label: rows[label]})
    return rows


# one frame of the "clock" observation: roll, pitch, yaw, 12 previous actions, sin, cos
FRAME, ACTIONS_AT, CLOCK_AT = 17, slice(3, 15), slice(15, 17)


def blank(where, value):
    """Replace part of every frame of the observation with `value`."""
    def edit(obs):
        frames = obs.reshape(-1, FRAME).copy()
        frames[:, where] = value
        return frames.ravel()
    return edit


def usual_actions(env_args, policy):
    """The policy's average previous action over a normal episode."""
    env = VenomWalkEnv(**env_args)
    obs, _ = env.reset(seed=100)
    seen, done = [], False
    while not done:
        obs, _, fell, timeout, _ = env.step(policy.act(obs))
        seen.append(obs.reshape(-1, FRAME)[-1, ACTIONS_AT])
        done = fell or timeout
    return np.mean(seen, 0)


def ablate():
    grounds = {"flat": {}, "rough": {"course": ("rough", 3)}, "incline": {"course": ("incline", 3)},
               "rough_incline": {"course": ("rough_incline", 3)}}
    out = {}
    for name in ("ppo_fast", "ppo_general"):
        policy = load(name)
        for ground, extra in grounds.items():
            env_args = dict(COURSE_ENV, **extra)
            edits = {"nothing": None, "roll and pitch": blank(slice(0, 2), 0.0), "yaw": blank(2, 0.0),
                     "all IMU": blank(slice(0, 3), 0.0), "actions (zero)": blank(ACTIONS_AT, 0.0),
                     "actions (usual)": blank(ACTIONS_AT, usual_actions(env_args, policy)),
                     "clock (frozen)": blank(CLOCK_AT, (0.0, 1.0))}
            print(f"\n{name} on {ground}")
            rows = {}
            for what, edit in edits.items():
                rows[what] = measure(env_args, policy, edit=edit)
                show({what: rows[what]}, ("distance_cm", "turned_deg", "sideways_cm", "fell", "slid_cm", "tilt_deg"))
            out[f"{name}/{ground}"] = rows
            save("ablate", out)
    return out


def clock(name):
    policy, rows = load(name), {}
    for period in (2.0, 1.5, 1.2, 1.0, 0.8, 0.65, 0.5):
        rows[f"{period} s"] = measure(dict(EXPERIMENTS[name]["env"], clock_period=period), policy)
        show({f"{period} s": rows[f"{period} s"]})
    return rows


def gait(name):
    rows, folder = {}, f"runs/{name}/checkpoints"
    steps = sorted(int(f.split("_")[1]) for f in os.listdir(folder) if f.endswith(".zip"))
    for n in steps:
        rows[str(n)] = measure(EXPERIMENTS[name]["env"], load(name, f"{folder}/model_{n}_steps.zip"), seeds=3)
        show({str(n): rows[str(n)]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("compare", "ablate", "clock", "gait"))
    p.add_argument("names", nargs="*")
    p.add_argument("--save", help="file name under runs/study (default: the command)")
    a = p.parse_args()
    if a.what == "ablate":
        ablate()
        return
    rows = compare(a.names) if a.what == "compare" else {"clock": clock, "gait": gait}[a.what](a.names[0])
    save(a.save or a.what, rows)


if __name__ == "__main__":
    main()
