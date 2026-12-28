"""Still mock-ups of other looks for the race video, from the same four rollouts.

    .venv/bin/python site-tools/tools/video_styles.py   -> runs/linkedin/style_{arena,paper}.png
"""
import os

from video_race import (ROOT, STAGES, W, H, ORANGE, WHITE, font, record)

import mujoco
import numpy as np
from PIL import Image, ImageDraw

SS = 2
LABELS = ["Untrained" if not k else f"{k}K" for k in STAGES]


def pose(model, states, t_index, x0, y0, x=0.0, y=0.0):
    """MjData at one control step, with the run's start moved to (x, y)."""
    d = mujoco.MjData(model)
    d.qpos[:] = states[t_index]
    d.qpos[0] += x - x0
    d.qpos[1] += y - y0
    mujoco.mj_forward(model, d)
    return d


def project(scene, fovy, size, point):
    """World point -> pixel, for the camera of the last update_scene."""
    cams = scene.camera
    pos = (np.array(cams[0].pos) + np.array(cams[1].pos)) / 2
    fwd, up = np.array(cams[0].forward), np.array(cams[0].up)
    right = np.cross(fwd, up)
    v = np.array(point) - pos
    f = size[1] / 2 / np.tan(np.radians(fovy) / 2)
    return size[0] / 2 + f * v.dot(right) / v.dot(fwd), size[1] / 2 - f * v.dot(up) / v.dot(fwd)


def line(scene, a, b, width, rgba):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array(rgba, np.float32))
    mid, half = (np.array(a) + b) / 2, (np.array(b) - a) / 2
    geom.size[:] = [max(abs(half[0]), width), max(abs(half[1]), width), 0.001]
    geom.pos[:] = mid
    scene.ngeom += 1


def arena(model, runs):
    """Four lanes running away from the camera, all in one dark scene."""
    lane, fovy, size = 0.52, 24, (W, H)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    keep = model.geom_matid[floor], model.geom_rgba[floor].copy(), model.geom_rgba.copy()
    model.geom_matid[floor], model.geom_rgba[floor] = -1, [0.075, 0.062, 0.055, 1]
    model.vis.global_.fovy = fovy
    renderer = mujoco.Renderer(model, H * SS, W * SS)
    ys = [lane * (1.5 - i) for i in range(4)]            # untrained on the left
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 0, -42, 7.9
    cam.lookat[:] = [0.92, 0.0, 0.0]
    datas = [pose(model, q, -1, q[0, 0], q[0, 1], 0.0, y) for (_, q), y in zip(runs, ys)]
    renderer.update_scene(datas[0], cam)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    for d in datas[1:]:
        mujoco.mjv_addGeoms(model, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)
    scene = renderer.scene
    for edge in np.arange(-2, 3) * lane:
        line(scene, [-0.3, edge, 0.001], [1.95, edge, 0.001], 0.004, [0.42, 0.34, 0.29, 1])
    line(scene, [0, -2 * lane, 0.0015], [0, 2 * lane, 0.0015], 0.008, [0.96, 0.48, 0.21, 1])
    for x in (0.4, 0.8, 1.2, 1.6):
        line(scene, [x, -2 * lane, 0.0012], [x, 2 * lane, 0.0012], 0.003, [0.3, 0.26, 0.23, 1])
    for (_, q), y in zip(runs, ys):                      # how far each got, as a strip on its lane
        reached = q[-1, 0] - q[0, 0]
        if reached > 0.02:
            line(scene, [0, y, 0.002], [reached, y, 0.002], 0.018, [0.96, 0.48, 0.21, 1])
    page = Image.fromarray(renderer.render()).resize(size, Image.LANCZOS)

    ramp = np.clip((np.arange(H) - 260) / 170, 0, 1)     # fade the top into the headline's background
    fade = Image.fromarray((ramp[:, None] * np.ones(W) * 255).astype(np.uint8))
    page = Image.composite(page, Image.new("RGB", size, (19, 15, 13)), fade)
    draw = ImageDraw.Draw(page)
    draw.text((W / 2, 92), "SIMULATION  ·  TRAINING STEPS", font=font(27), fill=ORANGE, anchor="mm")
    draw.text((W / 2, 180), "Learning to walk", font=font(88, "medium"), fill=WHITE, anchor="mm")
    for (_, q), y, label in zip(runs, ys, LABELS):
        px, py = project(scene, fovy, size, [-0.42, y, 0])
        cm = round(100 * (q[-1, 0] - q[0, 0]))
        best = label == LABELS[-1]
        draw.text((px, py + 8), f"{cm} cm", font=font(54, "bold"), fill=ORANGE if best else WHITE, anchor="mm")
        draw.text((px, py + 60), label, font=font(29, "medium"), fill=(170, 160, 152), anchor="mm")
    page.save("runs/linkedin/style_arena.png")
    renderer.close()
    model.geom_matid[floor], model.geom_rgba[floor] = keep[0], keep[1]


def ink(renderer, data, cam):
    """(line mask, body mask) of the robot: outlines where the part or the depth changes."""
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, cam)
    seg = renderer.render()[..., 0].copy()
    renderer.disable_segmentation_rendering()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, cam)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    robot = np.isin(seg, [g for g in range(renderer.model.ngeom) if renderer.model.geom_bodyid[g]])
    part = np.where(robot, seg + 1, 0)
    edge = np.zeros_like(robot)
    for axis in (0, 1):
        for shift in (1, 2):
            edge |= part != np.roll(part, shift, axis)
            edge |= robot & (np.abs(depth - np.roll(depth, shift, axis)) > 0.012)
    return edge, robot


def paper(model, runs):
    """Ink drawing on paper: four poses of each run over one another, the last one solid."""
    cream, black, orange = np.array([242, 236, 226.]), np.array([38, 32, 28.]), np.array([214, 92, 24.])
    panel_w, panel_h, span = 1000, 236, 2.35
    model.vis.global_.fovy = 10
    renderer = mujoco.Renderer(model, panel_h * SS, panel_w * SS)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = 90, -14
    cam.distance = span / (2 * np.tan(np.radians(5)) * panel_w / panel_h)
    cam.lookat[:] = [0.76, 0.0, 0.085]
    page = Image.new("RGB", (W, H), tuple(cream.astype(int)))
    draw = ImageDraw.Draw(page)
    for x in range(0, W, 36):
        draw.line([(x, 0), (x, H)], fill=(232, 224, 212))
    for y in range(0, H, 36):
        draw.line([(0, y), (W, y)], fill=(232, 224, 212))
    draw.text((46, 62), "SIMULATION  ·  REINFORCEMENT LEARNING", font=font(26), fill=tuple(orange.astype(int)))
    draw.text((46, 108), "Learning to walk", font=font(80, "medium"), fill=tuple(black.astype(int)))
    draw.text((46, 214), "Four points in training. Each drawing is one 10 s run, sampled four times.",
              font=font(28, "regular"), fill=(110, 100, 92))

    for n, ((times, q), label) in enumerate(zip(runs, LABELS)):
        top = 290 + n * 262
        best = n == len(runs) - 1
        colour = orange if best else black
        strip = np.array(page.crop((40, top, 40 + panel_w, top + panel_h))).astype(float)
        picks = np.linspace(0, len(q) - 1, 4).astype(int)
        for j, i in enumerate(picks):
            edge, robot = ink(renderer, pose(model, q, i, q[0, 0], q[0, 1]), cam)
            small = lambda m: np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(
                (panel_w, panel_h), Image.LANCZOS)).astype(float)[..., None] / 255
            strength = (0.22, 0.38, 0.6, 1.0)[j]
            body = small(robot) * (0.92 if j == 3 else 0.55)
            strip += body * (cream * 0.97 - strip)                       # hides what is behind
            strip += np.clip(small(edge) * 1.5, 0, 1) * strength * (colour - strip)
        page.paste(Image.fromarray(strip.clip(0, 255).astype(np.uint8)), (40, top))
        draw = ImageDraw.Draw(page)
        px = lambda x: 40 + panel_w / 2 + (x - 0.76) / span * panel_w
        base = top + panel_h - 20
        draw.line([(40, base), (40 + panel_w, base)], fill=(150, 138, 126), width=2)
        for cm in range(0, 161, 20):
            draw.line([(px(cm / 100), base), (px(cm / 100), base + (12 if cm % 40 == 0 else 6))],
                      fill=(150, 138, 126), width=2)
        reached = q[-1, 0] - q[0, 0]
        if reached > 0.02:
            draw.line([(px(0), base), (px(reached), base)], fill=tuple(orange.astype(int)), width=7)
        draw.text((48, top + 4), label + (" training steps" if STAGES[n] else ""), font=font(29),
                  fill=tuple(colour.astype(int)))
        draw.text((W - 48, top - 6), f"{round(100 * reached)} cm", font=font(48, "bold"),
                  fill=tuple(colour.astype(int)), anchor="ra")
    page.save("runs/linkedin/style_paper.png")
    renderer.close()


def main():
    os.chdir(ROOT)
    model, runs = record()
    model.vis.global_.offwidth, model.vis.global_.offheight = W * SS, H * SS
    os.makedirs("runs/linkedin", exist_ok=True)
    arena(model, runs)
    paper(model, runs)


if __name__ == "__main__":
    main()
