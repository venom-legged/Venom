"""Rough ground that changes from one episode to the next: a pool of height fields written into
the sim's gravel field (MuJoCo reads the heights live, so the model is not rebuilt)."""
import numpy as np
from venom.sim import model as vm

POOL = 64                   # layouts per environment
EASIEST = 0.01              # m
TRAIN_SEEDS = 1000          # training layouts use seeds from here up, so seeds 0.. stay unseen


def _blocks(amp, seed, pad=0.30):
    """Flat-topped blocks over the whole gravel field, with the same flat pad at the start."""
    h = vm.blocks_heights(amp, seed, vm.GRAVEL_SIZE, width=vm.GRAVEL_SIZE)
    c = np.linspace(-vm.GRAVEL_SIZE / 2, vm.GRAVEL_SIZE / 2, h.shape[0])
    return h * np.clip((np.hypot(c[None, :], c[:, None]) - pad) / 0.10, 0, 1)


def pool(gravel_max, blocks_max, rng):
    """POOL height maps (m), alternately gravel and blocks, each with its own tallest height."""
    maps = []
    for i in range(POOL):
        seed = TRAIN_SEEDS + int(rng.integers(10**6))
        make, top = (vm.gravel_heights, gravel_max) if i % 2 == 0 else (_blocks, blocks_max)
        maps.append(make(float(rng.uniform(EASIEST, top)), seed))
    return maps


def lay(model, heights):
    """Put one height map into a model built with a ("gravel", tallest, seed) terrain."""
    model.hfield_data[:] = np.clip((heights.ravel() + 0.001) / model.hfield_size[0, 2], 0, 1)


SLOPE_START = 0.35          # m ahead of the robot: flat up to here
SLOPE_X0, SLOPE_LENGTH, SLOPE_WIDTH = -0.5, 6.0, 2.0    # m: the patch, so the hill runs to 5.5 m ahead
SLOPE_TOP = 4.0             # m, tallest height the patch must hold (35 deg climbs 3.6 m by its end)


def slope_world(make, top=SLOPE_TOP, **kwargs):
    """A sim (`make`: Physics or SimWorld) with the patch that slope() writes into.  The sim's
    square gravel field ends 2 m ahead, which a fast policy walks off in one episode."""
    width, vm.ROUGH_WIDTH = vm.ROUGH_WIDTH, SLOPE_WIDTH     # read while the model is built
    try:
        return make(terrain=("rough", top, 0, SLOPE_X0, SLOPE_LENGTH), **kwargs)
    finally:
        vm.ROUGH_WIDTH = width


def slope(model, deg):
    """A uniform uphill of `deg` degrees from SLOPE_START to the end of the patch."""
    x = SLOPE_X0 + np.linspace(0, SLOPE_LENGTH, model.hfield_ncol[0])
    row = np.clip(x - SLOPE_START, 0, None) * np.tan(np.radians(deg))
    lay(model, np.tile(row, (model.hfield_nrow[0], 1)))


def redraw(world):
    """The renderer draws its own copy of the height field: send it the new heights, or the video
    shows the ground the model was built with."""
    import mujoco
    world.renderer._gl_context.make_current()
    mujoco.mjr_uploadHField(world.m, world.renderer._mjr_context, 0)
