"""The full RL video as ink drawings on paper: 20 s, 1080x1350 (4:5), for LinkedIn.

    .venv/bin/python site-tools/tools/video_full.py            -> runs/linkedin/venom_rl_v3.mp4, thumbnail.png
    .venv/bin/python site-tools/tools/video_full.py --stills   -> runs/linkedin/scenes.png

Scenes: the race through training (5 s), the trot against the learned gait (7 s), the trot against one policy
on three terrains (6 s), links (2 s).  Needs the models in runs/
and ../venom-web/assets/rl (the published numbers).
"""
import json, os, sys

from video_race import ROOT, STAGES, W, H, FPS, EPISODE, font, rollout
from video_styles import LABELS, pose, project, ink
from export_rl import OUT, env_of                        # the published numbers

import imageio
import mujoco
import numpy as np
import stable_baselines3 as sb3
from PIL import Image, ImageDraw
from venom.robot import constants as k
from venom.robot.runner import Stepper
from venom.rl import course as courses
from venom.rl import study
from venom.rl.configs import EXPERIMENTS
from venom.rl.env import VenomWalkEnv
from venom.rl.policies import Trained
from venom.sim import servo_spec

CREAM, BLACK, ORANGE = np.array([242, 236, 226.]), np.array([38, 32, 28.]), np.array([214, 92, 24.])
GREY, RULE, FAINT = (110, 100, 92), (150, 138, 126), (206, 196, 182)
FOVY, SS, LEFT, WIDE = 10, 2, 40, 1000
FEET = [f"foot_{n}" for n in "ABCD"]


def rgb(colour):
    return tuple(int(c) for c in colour)


def published(name):
    with open(os.path.join(OUT, name + ".json")) as f:
        return json.load(f)


# ---- recording --------------------------------------------------------------------------------

class Run:
    """One episode, sampled every control step (or 40 ms for a gait): time, joint positions, which
    feet are down and which servos are at their torque limit."""
    def __init__(self, env):
        self.env, self.t, self.q, self.down, self.hot, self.ids = env, [], [], [], [], None

    def sample(self, t):
        env, world = self.env, self.env.world
        dof = world.m.jnt_dofadr[world.m.actuator_trnid[:, 0]]
        self.t.append(t)
        self.q.append(world.d.qpos.copy())
        self.down.append(env._touching(env._feet()).copy())
        self.hot.append(np.abs(world.d.actuator_force) >= 0.98 * servo_spec.torque_limit(np.abs(world.d.qvel[dof])))

    def done(self):
        self.t, self.q = np.array(self.t), np.array(self.q)
        self.down, self.hot = np.array(self.down), np.array(self.hot)
        return self

    def at(self, t):
        return min(int(np.searchsorted(self.t, t)), len(self.t) - 1)

    def cm(self, i):
        return round(100 * (self.q[i, 0] - self.q[0, 0]))


def policy_run(env, policy):
    obs, _ = env.reset(seed=0)
    run, t0, done = Run(env), env.world.d.time, False
    run.sample(0.0)
    while not done:
        obs, _, fell, timeout, _ = env.step(policy.act(obs))
        run.sample(env.world.d.time - t0)
        done = fell or timeout
    return run.done()


def gait_run(mode, kind=None, rate=1.0):
    """A hand-written gait on the flat, or on the same course layout a policy gets.  rate shortens
    the gait's waits: 1.5 plays the same moves in two thirds of the time."""
    env = VenomWalkEnv(course=(kind, 0)) if kind else VenomWalkEnv()
    env.reset(seed=0)
    world, robot = env.world, env.robot
    robot.go2CreepStartPosition()
    world.advance(1.0)
    gait = Stepper(lambda: robot.cycle(getattr(k, mode)))
    run = Run(env)
    run.sample(0.0)
    owed = 0.0                                               # s of physics not yet stepped

    def advance(seconds):
        nonlocal owed
        owed += seconds / rate
        steps = int(owed / world.dt + 1e-9)
        if steps:
            world.advance(steps * world.dt)
            owed -= steps * world.dt
    for i in range(int(round(EPISODE * 50))):
        gait.run_for(0.02 * rate, advance)
        run.sample(0.02 * (i + 1))
    return run.done()


def trained(name, path=None):
    return Trained(path or f"runs/{name}/model.zip", EXPERIMENTS[name]["algo"])


TROT_RATE = 1.5             # the trot's fastest: it covered less ground both slower and faster


def record():
    data = {}
    env = env_of("ppo_fast")
    cfg = EXPERIMENTS["ppo_fast"]
    fresh = getattr(sb3, cfg["algo"])("MlpPolicy", env, seed=0, device="cpu", **cfg["kwargs"])

    class Untrained:
        def act(self, obs):
            return fresh.predict(obs, deterministic=False)[0]

    data["race"] = [policy_run(env, Untrained() if not s else
                               trained("ppo_fast", f"runs/ppo_fast/checkpoints/model_{s * 1000}_steps.zip"))
                    for s in STAGES]
    data["trot"] = gait_run("TROT")
    data["step"] = policy_run(env_of("ppo_step"), trained("ppo_step"))

    policy = trained("ppo_general")
    args = {a: v for a, v in EXPERIMENTS["ppo_general"]["env"].items() if a not in study.GROUND_ARGS}
    data["ground"], data["ground_trot"] = [], []
    for kind in ("incline", "hills", "rough"):
        env = VenomWalkEnv(course=(kind, 0), **args)
        run = policy_run(env, policy)
        c = env.ground.course
        run.ground = (c.x.copy(), c.y.copy(), c.heights.copy())
        data["ground"].append(run)
        data["ground_trot"].append(gait_run("TROT", kind, TROT_RATE))
        print(f"{kind}: trot {data['ground_trot'][-1].cm(-1)} cm", flush=True)
        print(f"{kind}: {run.cm(-1)} cm in {run.t[-1]:.1f} s", flush=True)

    print("race", [r.cm(-1) for r in data["race"]], "trot", data["trot"].cm(-1), "step", data["step"].cm(-1), flush=True)
    return data


# ---- drawing ----------------------------------------------------------------------------------

class Pen:
    """Draws the robot, as ink, into a panel of the page."""
    def __init__(self):
        env = VenomWalkEnv()
        self.model = env.world.m
        floor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.model.geom_group[floor] = 5                      # not drawn: the page is the ground
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = WIDE * SS, 500 * SS
        self.model.vis.global_.fovy = FOVY
        self.feet = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FEET]
        self.renderers = {}

    def view(self, height, span, lookat, elevation=-14):
        """A side camera showing `span` metres across a WIDE x height panel; returns a projector."""
        if height not in self.renderers:
            self.renderers[height] = mujoco.Renderer(self.model, height * SS, WIDE * SS)
        self.renderer, self.height = self.renderers[height], height
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 90, elevation
        self.cam.distance = span / (2 * np.tan(np.radians(FOVY / 2)) * WIDE / height)
        self.cam.lookat[:] = lookat
        self.renderer.update_scene(pose(self.model, self.zero, 0, 0, 0), self.cam)

        def at(point):
            x, y = project(self.renderer.scene, FOVY, (WIDE, height), point)
            return float(x), float(y)
        return at

    @property
    def zero(self):
        return self.model.qpos0[None]

    def data(self, q):
        d = mujoco.MjData(self.model)
        d.qpos[:] = q
        mujoco.mj_forward(self.model, d)
        return d

    def draw(self, q):
        """(line coverage, body coverage) of the robot in the current view."""
        edge, robot = ink(self.renderer, self.data(q), self.cam)

        def small(mask):
            image = Image.fromarray((mask * 255).astype(np.uint8)).resize((WIDE, self.height), Image.LANCZOS)
            return np.array(image).astype(float)[..., None] / 255
        edge[:3] = edge[-3:] = False                          # the outline pass wraps at the borders
        return small(edge), small(robot)

    def paste(self, page, top, layers, colour):
        """layers: (drawing, strength, body opacity), back to front."""
        box = (LEFT, top, LEFT + WIDE, top + self.height)
        strip = np.array(page.crop(box)).astype(float)
        for (edge, robot), strength, body in layers:
            strip += robot * body * (CREAM * 0.97 - strip)           # hides what is behind
            strip += np.clip(edge * 1.5, 0, 1) * strength * (colour - strip)
        page.paste(Image.fromarray(strip.clip(0, 255).astype(np.uint8)), (LEFT, top))


def sheet(kicker, title, sub, speed=None):
    """Squared paper with a heading."""
    page = Image.new("RGB", (W, H), rgb(CREAM))
    draw = ImageDraw.Draw(page)
    for x in range(0, W, 36):
        draw.line([(x, 0), (x, H)], fill=(232, 224, 212))
    for y in range(0, H, 36):
        draw.line([(0, y), (W, y)], fill=(232, 224, 212))
    draw.rectangle([0, 0, W, 46], fill=rgb(BLACK))          # drawings can pass for made up: say what they are
    draw.text((W / 2, 23), "MuJoCo physics simulation  ·  drawings generated from its data", font=font(24),
              fill=rgb(CREAM), anchor="mm")
    draw.text((46, 62), kicker, font=font(26), fill=rgb(ORANGE))
    if speed:
        draw.text((W - 46, 62), f"{speed}× SPEED", font=font(24), fill=GREY, anchor="ra")
    size = 80
    while draw.textlength(title, font=font(size, "medium")) > W - 92:
        size -= 2
    draw.text((46, 108), title, font=font(size, "medium"), fill=rgb(BLACK))
    draw.text((46, 214), sub, font=font(30, "regular"), fill=GREY)
    return page


def ruler(draw, at, top, y, x0, x1, step=0.2):
    """A scale along the ground: at(point) places metres on the page."""
    left, right = at((x0, 0, 0))[0], at((x1, 0, 0))[0]
    draw.line([(LEFT, y), (LEFT + WIDE, y)], fill=RULE, width=2)
    for n in range(int(np.floor(x0 / step)), int(np.ceil(x1 / step)) + 1):
        x = LEFT + at((n * step, 0, 0))[0]
        if LEFT <= x <= LEFT + WIDE:
            draw.line([(x, y), (x, y + (14 if n % 2 == 0 else 7))], fill=RULE, width=2)


def heading(draw, y, label, value, colour, size=48):
    draw.text((48, y + 8), label, font=font(30), fill=rgb(colour))
    draw.text((W - 48, y - 2), value, font=font(size, "bold"), fill=rgb(colour), anchor="ra")


# ---- scenes: each is a function of the time into the scene -------------------------------------

def race(pen, data):
    runs, speed, start = data["race"], 2, 1.5      # start: sim s, already moving
    base = sheet("SIMULATION  ·  REINFORCEMENT LEARNING", "From standing still to walking",
                 "One policy at four points in training. Distance in 10 s.", speed)
    at = pen.view(236, 2.35, [0.76, 0, 0.085])
    ghosts, paths = [], []
    for run in runs:
        x0, y0 = run.q[0, 0], run.q[0, 1]
        q = run.q.copy()
        q[:, 0] -= x0
        q[:, 1] -= y0
        run.local = q
        ghosts.append([(EPISODE * f, s, pen.draw(q[run.at(EPISODE * f)])) for f, s in ((0, .2), (1 / 3, .34), (2 / 3, .5))])
        paths.append([[at(pen.data(row).geom_xpos[g]) for row in q] for g in pen.feet])

    def frame(t):
        t = min(start + t * speed, EPISODE)
        page = base.copy()
        for n, (run, label) in enumerate(zip(runs, LABELS)):
            top = 290 + n * 262
            colour = ORANGE if n == 3 else BLACK
            i = run.at(t)
            trail = rgb(CREAM + 0.45 * (colour - CREAM))
            draw = ImageDraw.Draw(page)
            for path in paths[n]:
                if i > 1:
                    draw.line([(LEFT + x, top + y) for x, y in path[:i + 1]], fill=trail, width=2)
            layers = [(g, s, 0.55) for start, s, g in ghosts[n] if t > start + 0.3]
            pen.paste(page, top, layers + [(pen.draw(run.local[i]), 1.0, 0.92)], colour)
            draw = ImageDraw.Draw(page)
            reached = run.local[i, 0]
            base_y = top + 216
            ruler(draw, at, top, base_y, -0.4, 1.9)
            if reached > 0.02:
                draw.line([(LEFT + at((0, 0, 0))[0], base_y), (LEFT + at((reached, 0, 0))[0], base_y)],
                          fill=rgb(ORANGE), width=7)
            heading(draw, top - 4, label + (" training steps" if STAGES[n] else ""), f"{run.cm(i)} cm", colour)
        return page
    return frame, 5.0


def gaits(pen, data):
    speed = 1.5
    numbers = published("baseline")
    base = sheet("SAME ROBOT  ·  SAME SPEED", "Far less foot sliding",
                 "Where each foot touches the ground, over 10 s.", speed)
    rows = (("Hand-written trot", data["trot"], numbers["trot"]["slid"], BLACK),
            ("Learned gait", data["step"], numbers["ppo_step"]["slid"], ORANGE))
    span, mid = 1.5, 0.42
    at = pen.view(230, span, [mid, 0, 0.085])
    prepared = []
    for label, run, slid, colour in rows:
        q = run.q.copy()
        q[:, 0] -= q[0, 0]
        q[:, 1] -= run.q[0, 1]
        feet = np.array([[pen.data(row).geom_xpos[g].copy() for g in pen.feet] for row in q])
        step = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=2) * run.down[1:]
        total = np.concatenate([[0], np.cumsum(step.sum(1))])
        prepared.append((label, run, q, feet, total / total[-1] * slid, slid, colour))
    sx = lambda x: LEFT + WIDE / 2 + (x - mid) / span * WIDE

    def frame(t):
        t = min(t * speed, EPISODE)
        page = base.copy()
        for n, (label, run, q, feet, sliding, slid, colour) in enumerate(prepared):
            top = 278 + n * 532
            i = run.at(t)
            pen.paste(page, top + 62, [(pen.draw(q[i]), 1.0, 0.92)], colour)
            draw = ImageDraw.Draw(page)
            draw.text((48, top + 14), label, font=font(38), fill=rgb(colour))
            value = f"{round(sliding[i])} cm"
            draw.text((W - 48, top + 56), value, font=font(62, "bold"), fill=rgb(colour), anchor="rs")
            draw.text((W - 62 - draw.textlength(value, font=font(62, "bold")), top + 56), "foot sliding",
                      font=font(26, "regular"), fill=GREY, anchor="rs")
            # the footprints, seen from above, on the same scale along x
            middle = top + 408
            draw.rounded_rectangle([LEFT, middle - 108, LEFT + WIDE, middle + 108], radius=18,
                                   fill=(249, 245, 238), outline=FAINT, width=2)
            draw.text((W / 2, middle), "footprints, seen from above", font=font(22, "regular"), fill=GREY, anchor="mm")
            for j in range(1, i + 1):
                for f in range(4):
                    x, y = sx(feet[j, f, 0]), middle - (feet[j, f, 1]) / span * WIDE * 0.48
                    if run.down[j, f]:
                        px, py = sx(feet[j - 1, f, 0]), middle - (feet[j - 1, f, 1]) / span * WIDE * 0.48
                        if run.down[j - 1, f]:
                            draw.line([(px, py), (x, y)], fill=rgb(colour), width=8)
                        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=rgb(colour))
        return page
    return frame, 7.0


def ground(pen, data):
    """The learned policy and the hand-written trot on the same three layouts, from one start."""
    speed = 2
    base = sheet("SAME GROUND  ·  10 SECONDS", "Against the hand-written trot",
                 "Slopes up to 20°, bumps up to 4 cm. The trot is not tuned for speed.", speed)
    height, back = 312, 0.45                                 # panel height (px), lane behind the start (m)
    lanes = []
    for label, run, trot in zip(("Incline", "Hills", "Rough"), data["ground"], data["ground_trot"]):
        xs, ys, heights = run.ground
        start, side = run.q[0, 0], run.q[0, 1]
        rows = [int(np.argmin(np.abs(ys - (side + off)))) for off in (-0.17, 0.17)]
        samples = np.linspace(start - back, start + 1.85, 240)
        floor = np.interp(samples, xs, heights[rows[0]])
        low = floor.min() - 0.02                             # fit the whole lane: ground and both robots
        high = max(run.q[:, 2].max(), trot.q[:, 2].max()) + 0.09
        span = max(2.3, (high - low) * WIDE / height)
        view = ([start - back + span / 2, side, (low + high) / 2], span)
        samples = np.linspace(start - back, start - back + span, 240)
        lanes.append((label, run, trot, xs, heights, rows, side, samples, view, floor[0] < floor[-1]))

    def frame(t):
        t = min(t * speed, EPISODE)
        page = base.copy()
        for n, (label, run, trot, xs, heights, rows, side, samples, (lookat, span), left) in enumerate(lanes):
            top = 284 + n * 354
            at = pen.view(height, span, lookat, elevation=-6)
            draw = ImageDraw.Draw(page)

            def line(row, off):
                points = []
                for v in samples:
                    px, py = at((v, side + off, float(np.interp(v, xs, heights[row]))))
                    points.append((LEFT + min(max(px, 0), WIDE), top + 30 + min(max(py, 0), height)))
                return points
            draw.line(line(rows[1], 0.17), fill=FAINT, width=3)
            near = line(rows[0], -0.17)
            for p in range(2, len(near), 5):                    # hatching under the ground
                px, py = near[p]
                draw.line([(px, py + 3), (px - 16, py + 26)], fill=FAINT, width=2)
            i, j = run.at(t), trot.at(t)
            pen.paste(page, top + 30, [(pen.draw(trot.q[j]), 1.0, 0.92)], BLACK)
            pen.paste(page, top + 30, [(pen.draw(run.q[i]), 1.0, 0.92)], ORANGE)
            draw = ImageDraw.Draw(page)
            draw.line(near, fill=rgb(BLACK), width=3)
            # the numbers sit over whichever end of the lane is lower
            x = 48 if left else W - 300
            draw.rounded_rectangle([x - 10, top + 6, x + 262, top + 150], radius=14, fill=rgb(CREAM))
            draw.text((x, top + 14), label, font=font(30), fill=GREY)
            for k_, (value, who, colour) in enumerate(((run.cm(i), "learned", ORANGE), (trot.cm(j), "trot", BLACK))):
                y = top + 94 + 50 * k_
                draw.text((x + 150, y), f"{value} cm", font=font(44, "bold"), fill=rgb(colour), anchor="rs")
                draw.text((x + 164, y), who, font=font(26), fill=rgb(colour), anchor="ls")
        return page
    return frame, 6.0


def links(pen, data):
    base = sheet("SIMULATION ONLY", "Venom", "A 12-servo quadruped, trained with PPO in MuJoCo.")
    pen.view(440, 0.85, [0, 0, 0.085], elevation=-24)
    run = data["race"][3]
    q = run.q[0].copy()
    q[0] = q[1] = 0
    pen.paste(base, 300, [(pen.draw(q), 1.0, 0.92)], ORANGE)
    draw = ImageDraw.Draw(base)
    for y, label, url in ((850, "CODE", "github.com/venom-legged/Venom"),
                          (990, "SITE", "venom-legged.github.io/venom-web")):
        draw.text((52, y), label, font=font(30), fill=rgb(ORANGE))
        draw.text((52, y + 46), url, font=font(46, "medium"), fill=rgb(BLACK))
    draw.text((52, 1160), "The site works best on a desktop.", font=font(30, "regular"), fill=GREY)
    return (lambda t: base), 2.0


SCENES = (race, gaits, ground, links)
FADE = 8                             # frames of cross-fade between scenes


def main():
    os.chdir(ROOT)
    data = record()
    pen = Pen()
    os.makedirs("runs/linkedin", exist_ok=True)
    if "--stills" in sys.argv:
        stills = []
        for scene in SCENES:
            frame, seconds = scene(pen, data)
            stills.append(frame(seconds * 0.8))
        board = Image.new("RGB", (W * 3 + 48, H * 2 + 24), (60, 60, 60))
        for n, still in enumerate(stills):
            board.paste(still, ((n % 3) * (W + 24), (n // 3) * (H + 24)))
        board.resize((board.width // 2, board.height // 2), Image.LANCZOS).save("runs/linkedin/scenes.png")
        return
    race(pen, data)[0](EPISODE).save("runs/linkedin/thumbnail.png")     # the result, to upload with the video
    out = imageio.get_writer("runs/linkedin/venom_rl_v3.mp4", fps=FPS, codec="libx264", quality=9, macro_block_size=1)
    last = None
    for scene in SCENES:
        frame, seconds = scene(pen, data)
        for f in range(int(round(seconds * FPS))):
            page = frame(f / FPS)
            if last is not None and f < FADE:
                page = Image.blend(last, page, (f + 1) / (FADE + 1))
            out.append_data(np.array(page))
        last = page
        print(scene.__name__, "done", flush=True)
    out.close()
    print("runs/linkedin/venom_rl_v3.mp4")


if __name__ == "__main__":
    main()
