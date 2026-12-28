"""The opening of the RL video: ppo_fast at four points in training, racing from one start line.

    .venv/bin/python site-tools/tools/video_race.py            -> runs/linkedin/race.mp4
    .venv/bin/python site-tools/tools/video_race.py --still 5  -> one frame at 5 s, race.png
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_rl import ROOT, env_of                       # also puts the repo on sys.path

import imageio
import mujoco
import numpy as np
import stable_baselines3 as sb3
from PIL import Image, ImageDraw, ImageFont
from venom.rl.configs import EXPERIMENTS
from venom.rl.policies import Trained

RUN = "ppo_fast"
STAGES = (0, 400, 500, 800)          # thousand training steps
W, H = 1080, 1350                    # 4:5
FPS, SPEED, EPISODE = 30, 1.25, 10.0
PANEL_W, PANEL_H, PANEL_TOP, GAP = 1008, 196, 296, 14
LABEL_H = 50                         # the row above each lane
SPAN = 2.35                          # m of lane in view
SS = 2                               # supersampling of the 3D render
FINISH = 1.6                         # m, last distance mark

ORANGE, WHITE, GREY, INK = (244, 122, 53), (255, 255, 255), (168, 160, 154), (21, 17, 14)
FONT = "/System/Library/Fonts/Avenir Next.ttc"
FACE = dict(bold=0, demi=2, medium=5, regular=7)


def font(size, weight="demi"):
    return ImageFont.truetype(FONT, size, index=FACE[weight])


def rollout(env, policy):
    """(times, qpos) of one 10 s episode, one row per control step."""
    obs, _ = env.reset(seed=0)
    world = env.world
    t0, times, states, done = world.d.time, [0.0], [world.d.qpos.copy()], False
    while not done:
        obs, _, fell, timeout, _ = env.step(policy.act(obs))
        times.append(world.d.time - t0)
        states.append(world.d.qpos.copy())
        done = fell or timeout
    return np.array(times), np.array(states)


def record():
    env = env_of(RUN)
    cfg = EXPERIMENTS[RUN]
    fresh = getattr(sb3, cfg["algo"])("MlpPolicy", env, seed=0, device="cpu", **cfg["kwargs"])

    class Untrained:
        def act(self, obs):
            return fresh.predict(obs, deterministic=False)[0]

    runs = []
    for k in STAGES:
        policy = Untrained() if not k else Trained(f"runs/{RUN}/checkpoints/model_{k * 1000}_steps.zip", cfg["algo"])
        runs.append(rollout(env, policy))
        _, q = runs[-1]
        print(f"{k:>4}k steps: {100 * (q[-1, 0] - q[0, 0]):+.0f} cm", flush=True)
    return env.world.m, runs


def mark(scene, x, width, rgba):
    """A line across the lane at x."""
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.array([width, 0.6, 0.0008]),
                        np.array([x, 0.0, 0.0009]), np.eye(3).ravel(), np.array(rgba, np.float32))
    scene.ngeom += 1


class Lane:
    """One robot seen from the side by a camera that stays put, so distance reads left to right."""

    def __init__(self, model, renderer, times, states):
        self.m, self.d, self.renderer = model, mujoco.MjData(model), renderer
        self.times, self.states = times, states
        self.x0, self.y0 = states[0, 0], states[0, 1]
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 90, -18
        self.cam.distance = SPAN / (2 * np.tan(np.radians(6)) * PANEL_W / PANEL_H)

    def render(self, t):
        i = min(int(np.searchsorted(self.times, t)), len(self.times) - 1)
        self.d.qpos[:] = self.states[i]
        mujoco.mj_forward(self.m, self.d)
        self.cam.lookat[:] = [self.x0 + 0.76, self.y0, 0.085]
        self.renderer.update_scene(self.d, self.cam)
        scene = self.renderer.scene
        mark(scene, self.x0, 0.006, [0.96, 0.48, 0.21, 1])
        for x in np.arange(0.4, FINISH + 0.01, 0.4):
            mark(scene, self.x0 + x, 0.003, [0.85, 0.86, 0.88, 1])
        image = Image.fromarray(self.renderer.render()).resize((PANEL_W, PANEL_H), Image.LANCZOS)
        return image, 100 * (self.states[i, 0] - self.x0)


def background():
    y, x = np.mgrid[0:H, 0:W].astype(float)
    glow = sum(s * np.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
               for cx, cy, rx, ry, s in ((W, 0, 520, 420, 1.0), (0, H, 560, 520, 1.2)))
    rgb = np.array(INK, float) + np.clip(glow, 0, 1)[..., None] * np.array([52, 24, 6], float)
    return Image.fromarray(rgb.astype(np.uint8))


def compose(base, lanes, t):
    page = base.copy()
    draw = ImageDraw.Draw(page)
    x = (W - PANEL_W) // 2
    draw.text((x + 6, 72), "SIMULATION  ·  REINFORCEMENT LEARNING", font=font(26), fill=ORANGE)
    draw.text((x + 6, 122), "Learning to walk", font=font(76, "medium"), fill=WHITE)
    draw.text((x + 6, 232), "One policy, four points in training. Distance in 10 s.",
              font=font(31, "regular"), fill=GREY)
    mask = Image.new("L", (PANEL_W, PANEL_H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], radius=24, fill=255)
    for n, (k, lane) in enumerate(zip(STAGES, lanes)):
        top = PANEL_TOP + n * (LABEL_H + PANEL_H + GAP)
        image, cm = lane.render(t)
        page.paste(image, (x, top + LABEL_H), mask)
        best = k == STAGES[-1]
        line = top + LABEL_H - 12                   # shared baseline
        label = f"{k}K training steps" if k else "Untrained"
        draw.text((x + 8, line), label, font=font(29), fill=ORANGE if best else WHITE, anchor="ls")
        draw.text((x + PANEL_W - 8, line), f"{round(cm)} cm", font=font(46, "bold"),
                  fill=ORANGE if best else WHITE, anchor="rs")
    draw.text((W - x - 6, 74), f"{SPEED}× SPEED", font=font(24), fill=GREY, anchor="ra")
    return page


def main():
    os.chdir(ROOT)
    model, runs = record()
    model.vis.global_.offwidth, model.vis.global_.offheight = PANEL_W * SS, PANEL_H * SS
    model.vis.global_.fovy = 12          # long lens: little perspective along the lane
    renderer = mujoco.Renderer(model, PANEL_H * SS, PANEL_W * SS)
    lanes = [Lane(model, renderer, *run) for run in runs]
    base = background()
    os.makedirs("runs/linkedin", exist_ok=True)
    if "--still" in sys.argv:
        compose(base, lanes, float(sys.argv[sys.argv.index("--still") + 1])).save("runs/linkedin/race.png")
        return
    out = imageio.get_writer("runs/linkedin/race.mp4", fps=FPS, codec="libx264", quality=9, macro_block_size=1)
    for i in range(int(round(EPISODE / SPEED * FPS))):
        out.append_data(np.array(compose(base, lanes, i / FPS * SPEED)))
    for _ in range(FPS // 2):           # hold the result
        out.append_data(np.array(compose(base, lanes, EPISODE)))
    out.close()
    print("runs/linkedin/race.mp4")


if __name__ == "__main__":
    main()
