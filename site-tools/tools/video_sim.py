"""The full RL video as plain MuJoCo renders on the dark template: 36 s, 1080x1350 (4:5).

    .venv/bin/python site-tools/tools/video_sim.py            -> runs/linkedin/venom_rl_sim.mp4, thumbnail.png
    .venv/bin/python site-tools/tools/video_sim.py --stills   -> runs/linkedin/sim_scenes.png

Scenes: the race through training (6 s), the network at work (4 s), the reward built up term by term, then summarised (16 s), the trot against
the learned gait (7 s), both on three terrains (8 s), links (3 s).  Same recordings as video_full.py.
"""
import copy, io, os, subprocess, sys
from functools import lru_cache

from video_race import (ROOT, STAGES, W, H, FPS, EPISODE, ORANGE, WHITE, GREY, PANEL_W, PANEL_H,
                        LABEL_H, GAP, FINISH, Lane, background, font, mark)
from video_full import record, published, policy_run, trained, env_of

from venom.rl import course as courses

import imageio
import mujoco
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

SS, LEFT = 2, (W - PANEL_W) // 2
ORANGE_RGB = np.array([0.96, 0.48, 0.21])
GHOST, GHOST_RGB = (130, 205, 255), np.array([0.45, 0.78, 1.0])
REAL = "runs/linkedin/real.mp4"                                # footage of the robot, not in git


def page_of(kicker, title, sub, speed=None):
    page = background()
    draw = ImageDraw.Draw(page)
    draw.text((LEFT + 6, 72), kicker, font=font(26), fill=ORANGE)
    if speed:
        draw.text((W - LEFT - 6, 74), f"{speed}× SPEED", font=font(24), fill=GREY, anchor="ra")
    size = 72
    while draw.textlength(title, font=font(size, "medium")) > W - 2 * LEFT:
        size -= 2
    draw.text((LEFT + 6, 122), title, font=font(size, "medium"), fill=WHITE)
    draw.text((LEFT + 6, 228), sub, font=font(29, "regular"), fill=GREY)
    return page


def renderer_of(model, height, fovy=12):
    model.vis.global_.offwidth, model.vis.global_.offheight = PANEL_W * SS, 1000 * SS
    model.vis.global_.fovy = fovy
    return mujoco.Renderer(model, height * SS, PANEL_W * SS)


def camera(height, span, lookat, elevation):
    """A side camera showing `span` metres across the panel."""
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = 90, elevation
    cam.distance = span / (2 * np.tan(np.radians(6)) * PANEL_W / height)
    cam.lookat[:] = lookat
    return cam


def data_of(model, q):
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_forward(model, d)
    return d


def paste(page, image, top, height):
    mask = Image.new("L", (PANEL_W * SS, height * SS), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, PANEL_W * SS - 1, height * SS - 1], radius=24 * SS, fill=255)
    size = (PANEL_W, height)
    page.paste(Image.fromarray(image).resize(size, Image.LANCZOS), (LEFT, top), mask.resize(size, Image.LANCZOS))


def put(scene, kind, size, pos, rgba):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float), np.eye(3).ravel(),
                        np.array(rgba, np.float32))
    scene.ngeom += 1
    return geom


# ---- scenes: each is a function of the time into the scene -------------------------------------

def race(data):
    speed, start = 1.7, 1.5                                    # start: sim s, already moving
    base = page_of("SIMULATION  ·  REINFORCEMENT LEARNING", "From standing still to walking",
                   "One policy at four points in training. Distance in 10 s.", speed)
    model = data["race"][0].env.world.m
    renderer = renderer_of(model, PANEL_H)
    lanes = [Lane(model, renderer, run.t, run.q) for run in data["race"]]

    def frame(t):
        t = min(start + t * speed, EPISODE)
        page = base.copy()
        draw = ImageDraw.Draw(page)
        mask = Image.new("L", (PANEL_W, PANEL_H), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], radius=24, fill=255)
        for n, (steps, lane) in enumerate(zip(STAGES, lanes)):
            top = 296 + n * (LABEL_H + PANEL_H + GAP)
            image, cm = lane.render(t)
            page.paste(image, (LEFT, top + LABEL_H), mask)
            colour = ORANGE if n == 3 else WHITE
            line = top + LABEL_H - 12
            draw.text((LEFT + 8, line), f"{steps}K training steps" if steps else "Untrained",
                      font=font(29), fill=colour, anchor="ls")
            draw.text((LEFT + PANEL_W - 8, line), f"{round(cm)} cm", font=font(46, "bold"), fill=colour, anchor="rs")
        return page
    return frame, (EPISODE - start) / speed


def footprints(scene, run, feet, i, ink):
    """A dot where each foot has touched the floor, a smear where it slid."""
    for f in range(4):
        for j in range(1, i + 1):
            if not run.down[j, f]:
                continue
            here = [feet[j, f, 0], feet[j, f, 1], 0.001]
            put(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.008, 0.0008, 0], here, [*ink, 1])
            if run.down[j - 1, f]:
                smear = put(scene, mujoco.mjtGeom.mjGEOM_BOX, [1, 1, 1], here, [*ink, 1])
                mujoco.mjv_connector(smear, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006,
                                     np.array([*feet[j - 1, f, :2], 0.001]), np.array(here))


def from_start(run):
    """(joint positions with the start at the origin, foot positions, cumulative slide in m)."""
    model = run.env.world.m
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"foot_{n}") for n in "ABCD"]
    q = run.q.copy()
    q[:, 0] -= run.q[0, 0]
    q[:, 1] -= run.q[0, 1]
    feet = np.array([[data_of(model, row).geom_xpos[g].copy() for g in ids] for row in q])
    step = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=2) * run.down[1:]
    return q, feet, np.concatenate([[0], np.cumsum(step.sum(1))])


# venom/rl/rewards.py: simple, then what straight and step add to it
EQUATION = (r"$r = \exp\left[-\left(\frac{v_x - v^*}{v^*/2}\right)^{2}\right] + 0.2 - 2\,\theta^{2}"
            r" - 0.02\sum\,(\Delta a)^{2}$",
            r"$- \;0.5\,\psi^{2} \;-\; 20\,v_y^{2} \;-\; 0.05\,n_{\mathrm{limit}}$",
            r"$- \;1.0\,s_{\mathrm{feet}} \;-\; 0.05\,n_{\mathrm{hit}}$")
# what the symbols a version adds stand for
KEY = ((r"$v_x$ speed    $v^*$ target, 8 cm/s    $\theta$ tilt    $\Delta a$ change in action",),
       (r"$\psi$ turn from start    $v_y$ sideways speed    $n_{\mathrm{limit}}$ joints at their limit",),
       (r"$s_{\mathrm{feet}}$ foot sliding speed    $n_{\mathrm{hit}}$ self-collisions",))


@lru_cache(maxsize=None)
def maths(words, size, colour):
    """A line of typeset maths (Computer Modern) as a see-through picture, `size` px type."""
    figure = Figure(dpi=72)                                  # at 72 dpi a point is a pixel
    figure.text(0, 0, words, fontsize=size, color=[c / 255 for c in colour], math_fontfamily="cm")
    out = io.BytesIO()
    figure.savefig(out, format="png", dpi=72, transparent=True, bbox_inches="tight", pad_inches=0.02)
    return Image.open(out).convert("RGBA")


JOINTS = [f"{j}_{n}" for n in "ABCD" for j in ("yaw", "femur", "knee")]
INPUTS = (["roll", "pitch", "yaw"] + [f"last action {n} {j}" for n in "ABCD" for j in ("hip", "femur", "knee")]
          + ["clock sin", "clock cos"])
SCALE = np.array([8, 8, 8] + [1] * 14)                       # roll, pitch and yaw are small numbers in radians


def shade(value):
    """Orange for positive, white for negative, fainter the nearer zero."""
    alpha = int(255 * (0.08 + 0.92 * min(1.0, abs(value))))
    return (255, 106, 34, alpha) if value >= 0 else (216, 213, 206, alpha)


def network(seen, width, height):
    """The policy network at one instant, as the Learning page draws it."""
    k = 2                                                    # drawn large and shrunk, for smooth edges
    image = Image.new("RGB", (width * k, height * k), (30, 25, 22))      # RGB, so that alpha blends
    draw = ImageDraw.Draw(image, "RGBA")
    inputs, h1, h2, out = (seen[n] for n in ("inputs", "h1", "h2", "out"))
    top, span = 54, height - 72
    xi, x1, x2, xo = 232, 420, 690, width - 150
    y_in = lambda n: top + span * (n + 0.5) / 17
    y_out = lambda n: top + span * (n + (n // 3) * 0.6 + 0.5) / 13.8

    def block(x, n):
        return x + (n % 4) * 19 - 28, top + span / 2 + (n // 4 - 7.5) * 30

    def line(a, b, colour):
        draw.line([(a[0] * k, a[1] * k), (b[0] * k, b[1] * k)], fill=colour, width=k)

    def dot(x, y, r, colour):
        draw.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=colour)

    for n in range(17):                                      # only the busiest connections
        v = min(1.0, abs(inputs[n] * SCALE[n]))
        if v >= 0.25:
            for m in range(n % 4, 64, 5):
                line((xi + 14, y_in(n)), block(x1, m), (255, 106, 34, int(52 * v)))
    for n in range(12):
        for m in range(n % 3, 64, 6):
            line(block(x2, m), (xo - 10, y_out(n)), (255, 106, 34, int(72 * min(1.0, abs(out[n])))))
    for m in range(0, 64, 3):
        line(block(x1, m), block(x2, (m * 7) % 64), (255, 106, 34, int(46 * min(1.0, abs(h1[m])))))

    def text(x, y, words, size, colour, anchor):
        draw.text((x * k, y * k), words, font=font(size * k), fill=colour, anchor=anchor)

    for n, name in enumerate(INPUTS):
        text(xi - 12, y_in(n), name, 19, GREY, "rm")
        dot(xi + 6, y_in(n), 9, shade(inputs[n] * SCALE[n]))
    for x, layer in ((x1, h1), (x2, h2)):
        for n, v in enumerate(layer):
            dot(*block(x, n), 7, shade(v))
    for n, v in enumerate(out):
        y = y_out(n)
        draw.rectangle([xo * k, (y - 8) * k, (xo + 96) * k, (y + 8) * k], fill=(255, 255, 255, 20))
        a, b = sorted((xo + 48, xo + 48 + 48 * max(-1.0, min(1.0, v))))
        draw.rectangle([a * k, (y - 8) * k, b * k, (y + 8) * k], fill=ORANGE if v >= 0 else (230, 224, 214))
        if n % 3 == 1:
            text(xo + 108, y, "ABCD"[n // 3], 22, GREY, "lm")
    for x, words in ((xi - 80, "observation"), (x1, "64 units"), (x2, "64 units"), (xo + 48, "action")):
        text(x, 26, words, 22, WHITE, "mm")
    return image.resize((width, height), Image.LANCZOS)


def brain(data):
    """What goes through the network while the robot walks: the recording the Learning page plays."""
    speed, start, seconds = 0.4, 2.0, 4.0                    # slow, so the lights can be followed
    saved = published("brain")
    base = page_of("INSIDE THE POLICY  ·  TWO LAYERS OF 64", "What the network does",
                   "Tilt, heading, last actions and a clock in. 12 joint commands out.", speed)
    model = data["race"][0].env.world.m
    addresses = [model.joint(j).qposadr[0] for j in JOINTS]
    frames = np.array(saved["run"]["f"], float).reshape(-1, 20)
    seen = {name: np.array(saved[name], float) for name in ("inputs", "h1", "h2", "out")}
    for name in ("h1", "h2", "out"):
        seen[name] /= 100
    renderer = renderer_of(model, 330)

    def between(values, at):
        i = min(int(at), len(values) - 2)
        return values[i] + (values[i + 1] - values[i]) * min(1.0, at - i)

    def frame(t):
        at = (start + t * speed) * 25                        # recorded at 25 frames a second
        f = between(frames, at)
        q = model.qpos0.copy()
        q[:3] = f[:3] / 1000
        q[3:7] = f[3:7] / np.linalg.norm(f[3:7])
        q[addresses] = np.radians(f[7:19] / 10)
        renderer.update_scene(data_of(model, q), camera(330, 1.4, [q[0], q[1], 0.07], -20))
        page = base.copy()
        paste(page, renderer.render(), 282, 330)
        graph = network({name: between(values, at) for name, values in seen.items()}, PANEL_W, 690)
        mask = Image.new("L", graph.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, graph.width - 1, graph.height - 1], radius=24, fill=255)
        page.paste(graph, (LEFT, 628), mask)
        return page
    return frame, seconds


def reward(data):
    """The same walk as the reward gains a term: each version on the whole screen, seen from behind
    so it walks up the frame, then all three together on one page."""
    speed, full, small = 2.5, 800, 290
    turn = EPISODE / speed                                   # s for one walk
    numbers = published("rewards")
    pages = page_of("ONE TERM AT A TIME", "Designing the reward", "", speed)
    summary = page_of("SAME ROBOT  ·  THREE REWARDS", "What each term changed", "", speed)
    rows = (("1. Walk forward, level and smooth", "joints", "ppo_joints"),
            ("2. + penalty for turning and drifting", "straight", "ppo_straight"),
            ("3. + penalty for sliding feet", "step", "ppo_step"))
    lanes = []
    for label, key, name in rows:
        run = data[key]
        q, feet, slid = from_start(run)
        yaw = np.degrees(np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3])))
        turned = np.abs(yaw - yaw[0])
        final = numbers[name]
        middle = (min(q[:, 1].min(), 0) + max(q[:, 1].max(), 0)) / 2
        model = run.env.world.m
        behind = camera(full, 1.25, [0.42, middle, 0.02], -55)
        behind.azimuth = 0
        lanes.append((label, run, q, feet, turned / max(turned[-1], 1e-6) * final["turned"],
                      slid / slid[-1] * final["slid"], renderer_of(model, full), behind,
                      renderer_of(model, small), camera(small, 2.55, [0.42, middle, 0.02], -55)))

    def shot(lane, i, renderer, cam):
        _, run, q, feet = lane[:4]
        renderer.update_scene(data_of(renderer.model, q[i]), cam)
        mark(renderer.scene, 0.0, 0.006, [*ORANGE_RGB, 1])
        footprints(renderer.scene, run, feet, i, ORANGE_RGB)
        return renderer.render()

    def whole(n, now):
        lane = lanes[n]
        label, run, _, _, turned, slid, renderer, cam = lane[:8]
        i = run.at(now * speed)
        page = pages.copy()
        draw = ImageDraw.Draw(page)
        draw.text((LEFT + 8, 252), label, font=font(38), fill=ORANGE, anchor="ls")
        y = 270
        for m in range(n + 1):                               # the reward so far; this version's terms lit
            line = maths(EQUATION[m], 34, ORANGE if m == n else GREY)
            page.paste(line, (LEFT + (8 if m == 0 else 52), y), line)
            y += line.height + 14
        key = maths(KEY[n][0], 25, GREY)
        page.paste(key, (LEFT + 8, 510 - key.height - 14), key)
        paste(page, shot(lane, i, renderer, cam), 510, full)
        for x, head, value in ((LEFT + 24, "turns", f"{round(turned[i])}°"),
                               (LEFT + PANEL_W - 344, "feet slide", f"{round(slid[i])} cm")):
            draw.rounded_rectangle([x, 1140, x + 320, 1284], radius=20, fill=(30, 25, 22))
            draw.text((x + 160, 1172), head, font=font(28), fill=GREY, anchor="mm")
            draw.text((x + 160, 1236), value, font=font(72, "bold"), fill=WHITE, anchor="mm")
        return page

    def together(now):
        page = summary.copy()
        draw = ImageDraw.Draw(page)
        for n, lane in enumerate(lanes):
            label, run, _, _, turned, slid = lane[:6]
            top = 250 + n * 362
            i = run.at(now * speed)
            colour = ORANGE if n == 2 else WHITE
            draw.text((LEFT + 8, top + 30), label, font=font(30), fill=colour, anchor="ls")
            draw.text((LEFT + PANEL_W - 8, top + 30), f"turns {round(turned[i])}°   ·   slides {round(slid[i])} cm",
                      font=font(30, "bold"), fill=colour, anchor="rs")
            paste(page, shot(lane, i, lane[8], lane[9]), top + 50, small)
        return page

    def frame(now):
        n = int(now / turn)
        return whole(n, now - n * turn) if n < len(lanes) else together(now - len(lanes) * turn)
    return frame, (len(lanes) + 1) * turn


def sliding(data):
    speed, height, span, mid = 1.4, 434, 1.5, 0.42
    numbers = published("baseline")
    base = page_of("SAME ROBOT  ·  SAME SPEED", "Far less foot sliding",
                   "Where each foot has touched the ground, over 10 s.", speed)
    rows = (("Hand-written trot", data["trot"], numbers["trot"]["slid"], WHITE, [0.95, 0.95, 0.95]),
            ("Learned gait", data["step"], numbers["ppo_step"]["slid"], ORANGE, ORANGE_RGB))
    prepared = []
    for label, run, slid, colour, ink in rows:
        model = run.env.world.m
        feet_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"foot_{n}") for n in "ABCD"]
        q = run.q.copy()
        q[:, 0] -= q[0, 0]
        q[:, 1] -= run.q[0, 1]
        feet = np.array([[data_of(model, row).geom_xpos[g].copy() for g in feet_ids] for row in q])
        step = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=2) * run.down[1:]
        total = np.concatenate([[0], np.cumsum(step.sum(1))])
        prepared.append((label, run, q, feet, total / total[-1] * slid, colour, ink,
                         renderer_of(model, height), camera(height, span, [mid, 0, 0.035], -34)))

    def frame(t):
        t = min(t * speed, EPISODE)
        page = base.copy()
        draw = ImageDraw.Draw(page)
        for n, (label, run, q, feet, slid, colour, ink, renderer, cam) in enumerate(prepared):
            top = 292 + n * 522
            i = run.at(t)
            renderer.update_scene(data_of(renderer.model, q[i]), cam)
            scene = renderer.scene
            for f in range(4):                               # footprints: a dot, a smear where it slid
                for j in range(1, i + 1):
                    if not run.down[j, f]:
                        continue
                    here = [feet[j, f, 0], feet[j, f, 1], 0.001]
                    put(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.008, 0.0008, 0], here, [*ink, 1])
                    if run.down[j - 1, f]:
                        smear = put(scene, mujoco.mjtGeom.mjGEOM_BOX, [1, 1, 1], here, [*ink, 1])
                        mujoco.mjv_connector(smear, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006,
                                             np.array([*feet[j - 1, f, :2], 0.001]), np.array(here))
            paste(page, renderer.render(), top + 74, height)
            line = top + 58
            draw.text((LEFT + 8, line), label, font=font(36), fill=colour, anchor="ls")
            value = f"{round(slid[i])} cm"
            draw.text((LEFT + PANEL_W - 8, line), value, font=font(62, "bold"), fill=colour, anchor="rs")
            draw.text((LEFT + PANEL_W - 24 - draw.textlength(value, font=font(62, "bold")), line),
                      "foot sliding", font=font(26, "regular"), fill=GREY, anchor="rs")
        return page
    return frame, EPISODE / speed


def tinted(model):
    """Paint the robot orange; returns what puts it back."""
    robot = model.geom_bodyid > 0
    mat, rgba = model.geom_matid.copy(), model.geom_rgba.copy()
    colour = np.where(mat[:, None] >= 0, model.mat_rgba[np.maximum(mat, 0)], rgba)
    light = 0.45 + 0.55 * colour[:, :3].mean(1)
    model.geom_rgba[robot, :3] = ORANGE_RGB * light[robot, None]
    model.geom_matid[robot] = -1

    def restore():
        model.geom_matid[:], model.geom_rgba[:] = mat, rgba
    return restore


def strip(xs, ys, heights, side, x0, x1, half=0.3, dx=0.04, dy=0.1):
    """The course under the robot as tilted slabs, checkered: (half sizes, centre, rotation, colour)."""
    slabs = []
    for k, y in enumerate(np.arange(side - half, side + half + 1e-6, dy)):
        row = int(np.argmin(np.abs(ys - y)))
        x = np.arange(x0, x1, dx)
        z = np.interp(x, xs, heights[row])
        for n in range(len(x) - 1):
            run, rise = x[n + 1] - x[n], z[n + 1] - z[n]
            angle = np.arctan2(rise, run)
            rot = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
            thick = 0.025 if k == 0 else 0.006                  # the near edge shows its side
            centre = np.array([(x[n] + x[n + 1]) / 2, y, (z[n] + z[n + 1]) / 2]) - rot[:, 2] * thick
            light = (int(np.floor(x[n] / 0.12)) + k) % 2
            rgba = [0.58, 0.55, 0.50, 1] if light else [0.48, 0.45, 0.40, 1]
            slabs.append(([np.hypot(run, rise) / 2 + 0.001, dy / 2, thick], centre, rot, rgba))
    return slabs


def lowered(run):
    """A copy of a run on a course, moved down by the course's base height."""
    moved = copy.copy(run)
    moved.q = run.q.copy()
    moved.q[:, 2] -= courses.BASE
    return moved


def ghosted(model):
    """Paint the robot one pale blue, for the ghost; returns what puts it back."""
    robot = model.geom_bodyid > 0
    mat, rgba = model.geom_matid.copy(), model.geom_rgba.copy()
    model.geom_rgba[robot, :3] = GHOST_RGB
    model.geom_matid[robot] = -1

    def restore():
        model.geom_matid[:], model.geom_rgba[:] = mat, rgba
    return restore


def print_once(lanes, seen=set()):
    """The end-of-run figures, for checking and for the post."""
    if not seen:
        seen.add(1)
        for label, run, trot, _, _, _, costs in lanes:
            print(f"{label}: learned {run.cm(-1)} cm, slid {costs[0][0][-1]:.0f}, limit {costs[0][1][-1]:.1f}% | "
                  f"trot {trot.cm(-1)} cm, slid {costs[1][0][-1]:.0f}, limit {costs[1][1][-1]:.1f}%", flush=True)


def terrain(data):
    """The learned policy on three layouts, racing the hand-written trot as a see-through ghost."""
    speed, height, back = 1.25, 250, 0.45
    base = page_of("SAME GROUND  ·  10 SECONDS", "Racing a faster trot",
                   "The hand-written trot, with its timing tightened to its fastest.", speed)
    lanes = []
    for label, run, trot in zip(("Incline", "Hills", "Rough"), data["ground"], data["ground_trot"]):
        model = run.env.world.m
        xs, ys, heights = run.ground
        # the course sits about 2 m up, above the scene's light: draw everything back down at the floor
        heights = heights - courses.BASE
        run, trot = lowered(run), lowered(trot)
        start, side = run.q[0, 0], run.q[0, 1]
        row = int(np.argmin(np.abs(ys - side)))
        floor = np.interp(np.linspace(start - back, start + 1.85, 200), xs, heights[row])
        low = floor.min() - 0.05
        high = max(run.q[:, 2].max(), trot.q[:, 2].max()) + 0.11
        span = max(2.3, (high - low) * PANEL_W / height)
        cam = camera(height, span, [start - back + span / 2, side, (low + high) / 2], -12)
        # The course is a block 2 m wide, too deep to look at from the side.  Hide it and draw a strip
        # of the same heights along the robot's line instead.
        model.geom_group[model.geom_bodyid == 0] = 5
        slabs = strip(xs, ys, heights, side, start - back - 0.1, start - back + span + 0.1)
        model.vis.headlight.ambient[:] = 0.4
        costs = [(from_start(r)[2] * 100, np.cumsum(r.hot.mean(1)) / np.arange(1, len(r.t) + 1) * 100)
                 for r in (run, trot)]                       # feet slid (cm), time at the torque limit (%)
        lanes.append((label, run, trot, renderer_of(model, height), cam, slabs, costs))
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()

    def frame(t):
        t = min(t * speed, EPISODE)
        page = base.copy()
        draw = ImageDraw.Draw(page)
        for n, (label, run, trot, renderer, cam, slabs, costs) in enumerate(lanes):
            top = 280 + n * 350
            i, j = run.at(t), trot.at(t)
            model = renderer.model

            def shot(ghost):
                renderer.update_scene(data_of(model, run.q[i]), cam)
                for size, pos, rot, rgba in slabs:
                    geom = put(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, size, pos, rgba)
                    geom.mat[:] = rot
                mark(renderer.scene, run.q[0, 0], 0.006, [*ORANGE_RGB, 0])
                if ghost:
                    restore = ghosted(model)
                    first = renderer.scene.ngeom
                    mujoco.mjv_addGeoms(model, data_of(model, trot.q[j]), opt, pert,
                                        mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)
                    restore()
                    for g in range(first, renderer.scene.ngeom):
                        renderer.scene.geoms[g].emission = 0.5
                return renderer.render().astype(float)
            # the ghost is the difference it makes to the picture, laid back over at part strength
            solid = shot(False)
            paste(page, (solid + 0.5 * (shot(True) - solid)).clip(0, 255).astype(np.uint8), top + 52, height)
            line = top + 40
            draw.text((LEFT + 8, line), label, font=font(32), fill=WHITE, anchor="ls")
            x = LEFT + PANEL_W - 8
            for value, who, colour in ((trot.cm(j), "trot", GHOST), (run.cm(i), "learned", ORANGE)):
                draw.text((x, line), who, font=font(25), fill=colour, anchor="rs")
                x -= draw.textlength(who, font=font(25)) + 10
                draw.text((x, line), f"{value} cm", font=font(44, "bold"), fill=colour, anchor="rs")
                x -= 190
            base_y = top + 52 + height + 34                 # what each one pays for its distance
            for x, name, k_, unit in ((LEFT + 8, "feet slid", 0, " cm"), (LEFT + 520, "at torque limit", 1, "%")):
                draw.text((x, base_y), name, font=font(25), fill=GREY, anchor="ls")
                x += draw.textlength(name, font=font(25)) + 18
                for (values, at_), colour in zip(zip((costs[0][k_], costs[1][k_]), (i, j)), (ORANGE, GHOST)):
                    text = f"{round(values[at_])}{unit}"
                    draw.text((x, base_y), text, font=font(31, "bold"), fill=colour, anchor="ls")
                    x += draw.textlength(text, font=font(31, "bold")) + 20
        print_once(lanes)
        return page
    return frame, EPISODE / speed


def real_robot(start, seconds, height):
    """Frames of the robot walking (runs/linkedin/real.mp4, 1920x1080, filmed January 2019), cropped to
    the panel and following it down the picture as it comes towards the camera."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", REAL,
                          "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)

    def frame(t):
        n = min(int(round(t * FPS)), len(frames) - 1)
        k = n / (len(frames) - 1)
        wide = round(1250 + 550 * k)                           # pull back as it gets nearer
        tall = round(wide * height / PANEL_W)
        top = int(np.clip(500 + 290 * k - tall / 2, 0, 1080 - tall))
        left = (1920 - wide) // 2
        return Image.fromarray(frames[n][top:top + tall, left:left + wide]).resize((PANEL_W, height), Image.LANCZOS)
    return frame


def links(data):
    """The real robot above the simulated one, and where to find the rest."""
    seconds, high = 5.0, 400
    base = page_of("THE ROBOT AND ITS SIMULATION", "Venom",
                   "A 12-servo quadruped. The learned policy has only run in simulation.")
    draw = ImageDraw.Draw(base)
    for y, label, url in ((1188, "CODE", "github.com/venom-legged/Venom"),
                          (1250, "SITE", "venom-legged.github.io/venom-web")):
        draw.text((LEFT + 12, y), label, font=font(28), fill=ORANGE, anchor="ls")
        draw.text((LEFT + 112, y), url, font=font(38, "medium"), fill=WHITE, anchor="ls")
    draw.text((LEFT + 12, 1308), "The site works best on a desktop.", font=font(26, "regular"), fill=GREY, anchor="ls")
    run = data["step"]
    renderer = renderer_of(run.env.world.m, high)
    real = real_robot(6.5, seconds, high)
    mask = Image.new("L", (PANEL_W * SS, high * SS), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, PANEL_W * SS - 1, high * SS - 1], radius=24 * SS, fill=255)
    mask = mask.resize((PANEL_W, high), Image.LANCZOS)

    def tag(page, top, words, colour):
        draw = ImageDraw.Draw(page)
        width = draw.textlength(words, font=font(26))
        draw.rounded_rectangle([LEFT + 16, top + 16, LEFT + 56 + width, top + 66], radius=14, fill=(30, 25, 22))
        draw.text((LEFT + 36, top + 41), words, font=font(26), fill=colour, anchor="lm")

    def frame(t):                                            # both walk on while the links are up
        page = base.copy()
        page.paste(real(t), (LEFT, 290), mask)
        q = run.q[run.at(t + 2.0)]
        renderer.update_scene(data_of(renderer.model, q), camera(high, 1.3, [q[0], q[1], 0.085], -24))
        paste(page, renderer.render(), 710, high)
        tag(page, 290, "REAL ROBOT  ·  2019  ·  HAND-WRITTEN GAIT", WHITE)
        tag(page, 710, "SIMULATION  ·  LEARNED POLICY", ORANGE)
        return page
    return frame, seconds


SCENES = (race, brain, reward, sliding, terrain, links)
FADE = 8                             # frames of cross-fade between scenes


def main():
    os.chdir(ROOT)
    data = record()
    data["joints"] = policy_run(env_of("ppo_joints"), trained("ppo_joints"))
    data["straight"] = policy_run(env_of("ppo_straight"), trained("ppo_straight"))
    os.makedirs("runs/linkedin", exist_ok=True)
    if "--stills" in sys.argv:
        board = Image.new("RGB", (W * len(SCENES) + 24 * (len(SCENES) - 1), H), (90, 90, 90))
        for n, scene in enumerate(SCENES):
            frame, seconds = scene(data)
            board.paste(frame(seconds * (0.7 if scene is reward else 0.9)), (n * (W + 24), 0))
            if scene is reward:
                frame(seconds * 0.97).save("runs/linkedin/sim_summary.png")
        board.resize((board.width // 2, board.height // 2), Image.LANCZOS).save("runs/linkedin/sim_scenes.png")
        return
    race(data)[0](EPISODE).save("runs/linkedin/thumbnail.png")          # the result, to upload with the video
    out = imageio.get_writer("runs/linkedin/venom_rl_sim.mp4", fps=FPS, codec="libx264", quality=9,
                             macro_block_size=1)
    last = None
    for scene in SCENES:
        frame, seconds = scene(data)
        for f in range(int(round(seconds * FPS))):
            page = frame(f / FPS)
            if last is not None and f < FADE:
                page = Image.blend(last, page, (f + 1) / (FADE + 1))
            out.append_data(np.array(page))
        last = page
        print(scene.__name__, "done", flush=True)
    out.close()
    print("runs/linkedin/venom_rl_sim.mp4")


if __name__ == "__main__":
    main()
