"""Measurements for understanding what policies do and why:

    python -m venom.rl.study compare ppo_fast ppo_fast_no_clock     # NAME or NAME:path/to/model.zip
    python -m venom.rl.study ablate                                 # blank one input at a time
    python -m venom.rl.study clock ppo_fast                         # other clock cycle times
    python -m venom.rl.study gait ppo_fast                          # through the saved checkpoints
    python -m venom.rl.study terrains ppo_general ppo_slope         # every course, unseen layouts
    python -m venom.rl.study harder ppo_general ppo_slope           # steeper and bumpier than training

Policies run without exploration noise.  Each command prints a table and writes runs/study/*.json."""
import argparse, json, math, os
import numpy as np
from venom.sim import model as vm
from venom.sim import servo_spec
from . import course as courses
from . import terrain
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


GROUND_ARGS = ("terrain", "rough", "slope", "course")
# level: smooth slope deg, rough slope deg, bump height m, block height m (training: up to 20, 15, 0.04, 0.03)
LEVELS = {"harder": (25.0, 20.0, 0.05, 0.04), "hardest": (30.0, 25.0, 0.06, 0.05)}


class HardCourse(courses.Course):
    """A course at a fixed, worst-case level: straight slopes hold the angle, bumps their full height."""
    def __init__(self, model, seed, level):
        super().__init__(model, seed)
        self.seed, self.level = seed, level

    def lay(self, kind, rng):
        smooth_deg, rough_deg, bumps, blocks = self.level
        rough = kind.startswith("rough")
        most = rough_deg if rough else smooth_deg
        x = self.x
        knots = np.arange(courses.START, x[-1] + 0.6, 0.6)
        sign = 1.0 if kind.endswith("incline") else -1.0
        if kind.startswith("curved"):
            deg = sign * np.interp(x, knots, rng.uniform(0.6 * most, most, len(knots)))
        elif kind == "hills":
            deg = np.interp(x, knots, most * rng.choice([-1.0, 1.0], len(knots)))
        elif kind.endswith(("incline", "decline")):
            deg = np.full_like(x, sign * most)
        else:
            deg = np.zeros_like(x)
        deg = deg * np.clip((x - courses.START) / 0.15, 0, 1)
        self.grade = np.tan(np.radians(deg))
        self.profile = courses.BASE + np.cumsum(self.grade) * (x[1] - x[0])
        self.heights = np.tile(self.profile, (len(self.y), 1))
        if rough:                   # even seeds: bumps, odd: blocks
            make, top = (vm.rough_heights, bumps) if self.seed % 2 == 0 else (vm.blocks_heights, blocks)
            over = make(top, 500 + self.seed, terrain.SLOPE_LENGTH)
            self.heights = self.heights + over * np.clip((x - courses.START) / 0.08, 0, 1)
        terrain.lay(self.model, self.heights)


def on_course(name, policy, kind, seeds, level=None):
    """Mean distance, sideways drift and falls of one policy on one kind of course."""
    env_args = {k: v for k, v in EXPERIMENTS[name]["env"].items() if k not in GROUND_ARGS}
    runs = []
    for seed in range(seeds):
        env = VenomWalkEnv(course=(kind, seed), **env_args)
        if level:
            env.ground.course = HardCourse(env.world.m, seed, level)
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, fell, timeout, info = env.step(policy.act(obs))
            done = fell or timeout
        runs.append((100 * info["distance"], 100 * abs(env.y), fell))
    distance, sideways, fell = map(np.array, zip(*runs))
    return dict(distance_cm=float(distance.mean()), worst_cm=float(distance.min()),
                sideways_cm=float(sideways.mean()), falls=int(fell.sum()))


def terrains(names, levels=None):
    """levels None: the training range, 5 layouts per kind.  Otherwise LEVELS, 6 layouts per kind."""
    rows = {}
    for name in names:
        policy = load(name)
        for label, level in (levels or {"training": None}).items():
            kinds = [k for k in courses.KINDS if not (level and k == "flat")]
            for kind in kinds:
                r = rows[f"{name}/{label}/{kind}"] = on_course(name, policy, kind, 6 if level else 5, level)
                print(f"{name:14} {label:9} {kind:15} {r['distance_cm']:4.0f} cm (worst {r['worst_cm']:4.0f})  "
                      f"sideways {r['sideways_cm']:3.0f} cm  falls {r['falls']}", flush=True)
            mean = np.mean([rows[f"{name}/{label}/{k}"]["distance_cm"] for k in kinds])
            print(f"{name:14} {label:9} {'mean':15} {mean:4.0f} cm", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("compare", "ablate", "clock", "gait", "terrains", "harder"))
    p.add_argument("names", nargs="*")
    p.add_argument("--save", help="file name under runs/study (default: the command)")
    a = p.parse_args()
    if a.what == "ablate":
        ablate()
        return
    if a.what != "compare" and not a.names:
        p.error(f"{a.what} needs an experiment name")
    if a.what in ("terrains", "harder"):
        rows = terrains(a.names, LEVELS if a.what == "harder" else None)
    else:
        rows = compare(a.names) if a.what == "compare" else {"clock": clock, "gait": gait}[a.what](a.names[0])
    save(a.save or a.what, rows)


if __name__ == "__main__":
    main()
