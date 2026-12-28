"""Write assets/rl/*.json (in the venom-web checkout, $VENOM_WEB or ../venom-web): replays of the
trained policies in the sim, and the numbers the Learning page plots.

    .venv/bin/python site-tools/tools/export_rl.py

Needs the models in runs/ and the study results runs/study/{ablate,forward}.json
(python -m venom.rl.study, see venom/rl/README.md).

A replay is 10 s at 25 frames a second.  A frame is 20 integers: trunk x y z (mm), trunk
quaternion w x y z (x1000), 12 joint angles (0.1 deg; yaw, femur, knee of legs A-D, as the sim's
joints) and which feet are down (bit 0 = leg A)."""
import csv, json, math, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
WEB = os.environ.get("VENOM_WEB") or os.path.join(ROOT, "..", "venom-web")
OUT = os.path.join(WEB, "assets", "rl")

import numpy as np
import torch
import stable_baselines3 as sb3
from venom.rl import course as courses
from venom.rl import study
from venom.rl.configs import EXPERIMENTS
from venom.rl.env import VenomWalkEnv
from venom.rl.policies import Trained
from venom.sim import servo_spec

JOINTS = [f"{j}_{n}" for n in "ABCD" for j in ("yaw", "femur", "knee")]
EVERY = 2                   # control steps per replay frame: 50 Hz -> 25 Hz


def frame(env, base):
    world = env.world
    addr = [world.m.joint(j).qposadr[0] for j in JOINTS]
    q = world.d.qpos
    down = env._touching(env._feet())
    return ([round(1000 * q[0]), round(1000 * q[1]), round(1000 * (q[2] - base))]
            + [round(1000 * v) for v in q[3:7]]
            + [round(10 * math.degrees(q[a])) for a in addr]
            + [int(sum(1 << i for i, d in enumerate(down) if d))])


def replay(env, policy, seed=0, edit=None, watch=None, base=0.0, begin=None):
    """One episode as {f: flat list of frames, cm: distance, fell}."""
    obs, _ = env.reset(seed=seed)
    frames, done, step, info = frame(env, base), False, 0, {}
    if begin:
        begin()
    while not done:
        seen = edit(obs) if edit else obs
        action = policy.act(seen)
        if watch and step % EVERY == 0:
            watch(seen, action)
        obs, _, fell, timeout, info = env.step(action)
        step += 1
        if step % EVERY == 0:
            frames += frame(env, base)
        done = fell or timeout
    return dict(f=frames, cm=round(100 * info["distance"]), fell=bool(fell))


def env_of(name, **changes):
    return VenomWalkEnv(**dict(EXPERIMENTS[name]["env"], **changes))


def write(name, data):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"{path}  {os.path.getsize(path) / 1024:.0f} KB", flush=True)


def result(name):
    with open(os.path.join("runs", "study", name + ".json")) as f:
        return json.load(f)


def activations(net):
    """A replay's `watch`: what goes into the policy network, both hidden layers and what comes out."""
    layers = list(net.mlp_extractor.policy_net)         # Linear, Tanh, Linear, Tanh
    seen = dict(inputs=[], h1=[], h2=[], out=[])

    def watch(obs, action):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32)[None]
            h1 = layers[1](layers[0](x))
            h2 = layers[3](layers[2](h1))
        seen["inputs"].append([round(float(v), 3) for v in obs[-study.FRAME:]])
        seen["h1"].append([round(float(v) * 100) for v in h1[0]])
        seen["h2"].append([round(float(v) * 100) for v in h2[0]])
        seen["out"].append([round(float(v) * 100) for v in np.clip(action, -1, 1)])
    return watch, seen


def training():
    """ppo_fast through its checkpoints, and its learning curve."""
    name = "ppo_fast"
    env = env_of(name)
    torch.manual_seed(1)
    cfg = EXPERIMENTS[name]
    fresh = getattr(sb3, cfg["algo"])("MlpPolicy", env, seed=0, device="cpu", **cfg["kwargs"])

    class Untrained:            # a new network, sampling as it does while it learns
        def act(self, obs):
            return fresh.predict(obs, deterministic=False)[0]

    stops = []
    for steps in (0, 100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000):
        policy = Untrained() if not steps else Trained(f"runs/{name}/checkpoints/model_{steps * 1000}_steps.zip", cfg["algo"])
        net = (policy.model if steps else fresh).policy
        watch, seen = activations(net)
        stops.append(dict(k=steps, **replay(env, policy, watch=watch), **seen))
    with open(f"runs/{name}/progress.csv") as f:
        curve = [[int(float(r["time/total_timesteps"])), round(100 * float(r["walk/distance_m"]), 1)]
                 for r in csv.DictReader(f) if r.get("walk/distance_m")]
    params = sum(p.numel() for p in [*net.mlp_extractor.policy_net.parameters(), *net.action_net.parameters()])
    write("training", dict(curve=curve, stops=stops, params=int(params)))


def brain():
    """ppo_fast on flat ground, with what goes in and comes out of its network at every frame."""
    env, policy = env_of("ppo_fast"), study.load("ppo_fast")
    net = policy.model.policy
    layers = list(net.mlp_extractor.policy_net)         # Linear, Tanh, Linear, Tanh
    seen = dict(inputs=[], h1=[], h2=[], out=[])

    def watch(obs, action):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32)[None]
            h1 = layers[1](layers[0](x))
            h2 = layers[3](layers[2](h1))
        latest = obs[-study.FRAME:]
        seen["inputs"].append([round(float(v), 3) for v in latest])
        seen["h1"].append([round(float(v) * 100) for v in h1[0]])
        seen["h2"].append([round(float(v) * 100) for v in h2[0]])
        seen["out"].append([round(float(v) * 100) for v in np.clip(action, -1, 1)])

    run = replay(env, policy, watch=watch)
    write("brain", dict(run=run, params=int(sum(p.numel() for p in net.mlp_extractor.policy_net.parameters())
                                            + sum(p.numel() for p in net.action_net.parameters())), **seen))


def rewards():
    cards = {}
    for name in ("ppo_joints", "ppo_straight", "ppo_step", "ppo_no_speed_limit", "ppo_fast_no_clock",
                 "ppo_forward_no_clock"):
        policy = study.load(name)
        m = study.measure(EXPERIMENTS[name]["env"], policy)
        cards[name] = dict(run=replay(env_of(name), policy),
                           cm=round(m["distance_cm"]), turned=round(m["turned_deg"]), slid=round(m["slid_cm"]),
                           limit=round(m["at_limit_pct"]), power=round(m["power_w"], 1))
    write("rewards", cards)


def senses():
    """One input blanked at a time (flat ground), and the retrained-without-it runs."""
    ablate, out = result("ablate"), {"blanked": {}}
    for name in ("ppo_fast", "ppo_general"):
        policy = study.load(name)
        usual = study.usual_actions(study.COURSE_ENV, policy)
        edits = {"nothing": None,
                 "roll and pitch": study.blank(slice(0, 2), 0.0), "yaw": study.blank(2, 0.0),
                 "actions (usual)": study.blank(study.ACTIONS_AT, usual),
                 "clock (frozen)": study.blank(study.CLOCK_AT, (0.0, 1.0))}
        env = VenomWalkEnv(**study.COURSE_ENV)
        out["blanked"][name] = {k: dict(run=replay(env, policy, edit=e), cm=round(ablate[f"{name}/flat"][k]["distance_cm"]))
                                for k, e in edits.items()}
    out["retrained"] = {k: round(v["distance_cm"]) for k, v in result("forward").items()}
    write("senses", out)


class Effort:
    """Servo torque and how steady the body is, sampled the same way for a policy and a gait.
    Torque every physics step; the body's velocity and tilt every 20 ms, jerk by differences."""
    def __init__(self, env):
        self.env, self.on = env, False
        world = env.world
        dof = world.m.jnt_dofadr[world.m.actuator_trnid[:, 0]]
        self.every = max(int(round(0.02 / world.dt)), 1)
        self.torque, self.limit, self.power, self.vel, self.tilt, self.n = [], [], [], [], [], 0
        then = world.on_substep

        def sample():
            then()
            if not self.on:
                return
            force, speed = np.abs(world.d.actuator_force), np.abs(world.d.qvel[dof])
            self.torque.append(float(np.mean(force ** 2)))
            self.limit.append(float(np.mean(force >= 0.98 * servo_spec.torque_limit(speed))))
            self.power.append(float(np.sum(force * speed)))
            self.n += 1
            if self.n % self.every == 0:
                _, _, roll, pitch = world.trunk_pose()
                self.vel.append(world.d.qvel[:3].copy())
                self.tilt.append(math.hypot(roll, pitch))
        world.on_substep = sample

    def start(self):
        self.on = True

    def result(self):
        """Totals for the table, and one value per 40 ms (a replay frame) for the graphs."""
        acc = np.diff(np.array(self.vel), axis=0) / 0.02
        jerk = np.linalg.norm(np.diff(acc, axis=0) / 0.02, axis=1)
        def per_frame(x, width):
            return [float(np.mean(x[i:i + width])) for i in range(0, len(x) - width + 1, width)]
        torque = [math.sqrt(v) for v in per_frame(self.torque, 2 * self.every)]
        return dict(
            torque=round(math.sqrt(float(np.mean(self.torque))), 2), limit=round(100 * float(np.mean(self.limit)), 1),
            power=round(float(np.mean(self.power)), 1), tilt=round(math.sqrt(float(np.mean(np.square(self.tilt)))), 1),
            jerk=round(math.sqrt(float(np.mean(jerk ** 2)))),
            series=dict(torque=[round(v, 3) for v in torque], tilt=[round(v, 2) for v in per_frame(self.tilt, 2)],
                        jerk=[round(v) for v in per_frame(jerk, 2)]))


TROT_RATE = 1.5     # the trot's fastest: waits divided by this.  It covered less ground both slower and faster


def paced(world, rate):
    """world.advance for a gait played `rate` times as fast: the same moves, shorter waits."""
    owed = 0.0

    def advance(seconds):
        nonlocal owed
        owed += seconds / rate
        steps = int(owed / world.dt + 1e-9)
        if steps:
            world.advance(steps * world.dt)
            owed -= steps * world.dt
    return advance


def flat_gait(mode, seconds=10.0, rate=1.0):
    """An open-loop gait on the level floor: replay, distance and how far the feet slid."""
    from venom.robot import constants as k
    from venom.robot.runner import Stepper
    env = VenomWalkEnv()
    env.reset(seed=0)
    world, robot = env.world, env.robot
    robot.go2CreepStartPosition()
    world.advance(1.0)
    gait = Stepper(lambda: robot.cycle(getattr(k, mode)))
    start = float(world.trunk_pose()[0][0])
    env._last_feet, env._slid, env._count = env._feet(), 0.0, 0
    frames = frame(env, 0.0)
    effort = Effort(env)
    effort.start()
    advance = paced(world, rate)
    for _ in range(int(round(seconds * 25))):
        gait.run_for(0.04 * rate, advance)
        frames += frame(env, 0.0)
    cm = round(100 * (float(world.trunk_pose()[0][0]) - start))
    return dict(run=dict(f=frames, cm=cm, fell=False), cm=cm, slid=round(100 * env._slid), **effort.result())


def baseline():
    """The open-loop gaits against the policy rewarded for the same job (ppo_step) and the faster one."""
    out = {name: flat_gait(mode) for name, mode in (("creep", "CREEP"), ("trot", "TROT"))}
    out["trot_fast"] = flat_gait("TROT", rate=TROT_RATE)
    for name in ("ppo_step", "ppo_fast"):
        policy = study.load(name)
        m = study.measure(EXPERIMENTS[name]["env"], policy)
        env = env_of(name)
        effort = Effort(env)
        run = replay(env, policy, begin=effort.start)
        out[name] = dict(run=run, cm=round(m["distance_cm"]), slid=round(m["slid_cm"]), **effort.result())
    write("baseline", out)
    print({n: {k: v for k, v in o.items() if k not in ("run", "series")} for n, o in out.items()})


def lane(env, run):
    """The ground the replay crossed, as a coarse grid: x, y (m) and heights (mm) from the start."""
    far = max(run["f"][0::20]) / 1000
    x = np.arange(-0.4, far + 0.55, 0.04)
    y = np.arange(-0.34, 0.35, 0.034)
    if not env.ground.uneven:
        return None
    c = env.ground.course
    rows = [int(np.argmin(np.abs(c.y - v))) for v in y]
    z = [[round(1000 * (float(np.interp(v, c.x, c.heights[r])) - courses.BASE)) for v in x] for r in rows]
    return dict(x0=round(float(x[0]), 3), dx=0.04, y0=round(float(y[0]), 3), dy=0.034, z=z)


def open_loop(mode, kind, seed, level=None, seconds=10.0, rate=1.0):
    """One of the hand-written gaits (venom/robot/gaits), as it is, on the same course the policies
    get.  No slope levelling, no touch-down feedback, no steering.  Stops if the robot falls."""
    from venom.robot import constants as k
    from venom.robot.runner import Stepper
    from venom.rl.env import FALL_TILT
    env = VenomWalkEnv(course=(kind, seed))
    if level:
        env.ground.course = study.HardCourse(env.world.m, seed, level)
    env.reset(seed=seed)
    world, robot = env.world, env.robot
    robot.go2CreepStartPosition()
    world.advance(1.0)
    gait = Stepper(lambda: robot.cycle(getattr(k, mode)))
    start = float(world.trunk_pose()[0][0])
    frames, fell = frame(env, courses.BASE), False
    env._last_feet, env._slid, env._count = env._feet(), 0.0, 0
    effort, advance = Effort(env), paced(world, rate)
    effort.start()
    for step in range(1, int(round(seconds / env.period)) + 1):
        gait.run_for(env.period * rate, advance)
        env._read_state()
        fell = env.tilt > FALL_TILT + env.ground.fall_lean or env.clearance < 0.5 * env.z0
        if step % EVERY == 0:
            frames += frame(env, courses.BASE)
        if fell:
            break
    return dict(f=frames, cm=round(100 * (float(world.trunk_pose()[0][0]) - start)), fell=bool(fell),
                slid=100 * env._slid, limit=effort.result()["limit"])


def open_terrain():
    """Add the open-loop gaits to the terrain files: a replay on each course, and the mean distance
    over the same layouts the policies are averaged on (training level).  The trot is played at its
    fastest, and its foot slip and time at the torque limit are kept beside the mixed-terrain
    policy's, measured the same way.  Run after `terrain`."""
    with open(os.path.join(OUT, "ground.json")) as f:
        summary = json.load(f)
    policy = study.load("ppo_general")
    args = {k: v for k, v in EXPERIMENTS["ppo_general"]["env"].items() if k not in study.GROUND_ARGS}
    for kind, row in summary["training"].items():
        with open(os.path.join(OUT, f"ground_training_{kind}.json")) as f:
            data = json.load(f)
        for name, mode, rate in (("trot", "TROT", TROT_RATE), ("creep", "CREEP", 1.0)):
            runs = [open_loop(mode, kind, seed, rate=rate) for seed in range(5)]
            data[name] = dict(run={k: runs[0][k] for k in ("f", "cm", "fell")})
            row[name] = round(float(np.mean([r["cm"] for r in runs])))
            if name == "trot":
                row["trot_slid"] = round(float(np.mean([r["slid"] for r in runs])))
                row["trot_limit"] = round(float(np.mean([r["limit"] for r in runs])))
                row["trot_falls"] = sum(r["fell"] for r in runs)
        runs = [study.episode(VenomWalkEnv(course=(kind, seed), **args), policy, seed) for seed in range(5)]
        row["general_slid"] = round(float(np.mean([r["slid_cm"] for r in runs])))
        row["general_limit"] = round(float(np.mean([r["at_limit_pct"] for r in runs])))
        write(f"ground_training_{kind}", data)
        print(kind, row, "policy distance re-measured", round(float(np.mean([r["distance_cm"] for r in runs]))),
              flush=True)
    write("ground", summary)


def terrain():
    """Flat-trained against all-terrain on the same layout of every kind, at two levels."""
    policies = {n: study.load(n) for n in ("ppo_fast", "ppo_general")}
    summary = {}
    for level in ("training", "harder"):
        for kind in courses.KINDS:
            if level == "harder" and kind == "flat":
                continue
            data = {}
            for name, policy in policies.items():
                args = {k: v for k, v in EXPERIMENTS[name]["env"].items() if k not in study.GROUND_ARGS}
                env = VenomWalkEnv(course=(kind, 0), **args)
                if level == "harder":
                    env.ground.course = study.HardCourse(env.world.m, 0, study.LEVELS["harder"])
                run = replay(env, policy, base=courses.BASE)
                data[name] = dict(run=run, ground=lane(env, run))
            write(f"ground_{level}_{kind}", data)
            seeds, at = (5, None) if level == "training" else (6, study.LEVELS["harder"])     # as in the docs
            summary.setdefault(level, {})[kind] = {
                n: round(study.on_course(n, p, kind, seeds, at)["distance_cm"]) for n, p in policies.items()}
    write("ground", summary)


if __name__ == "__main__":
    os.chdir(ROOT)
    parts = sys.argv[1:] or ["training", "brain", "rewards", "senses", "terrain", "open_terrain", "baseline"]
    for part in parts:
        globals()[part]()
