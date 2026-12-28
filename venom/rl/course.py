"""Courses: the ground for a general walking policy, one kind per episode, all walked along +x.

A course is a height profile along x (flat, a straight or curved climb or descent) plus, for the
rough kinds, bumps or blocks on top.  It is written into one tall height-field patch.  The start
is BASE above the floor so that the ground can also go down."""
import numpy as np
from venom.sim import model as vm
from . import terrain

KINDS = ("flat", "incline", "decline", "curved_incline", "curved_decline", "hills",
         "rough", "rough_incline", "rough_decline")
BASE = 2.2                  # m, height of the start above the floor
TOP = 4.5                   # m, tallest height the patch holds
MAX_DEG = 20.0              # steepest ground
MAX_ROUGH_DEG = 15.0        # steepest ground that is also rough
MAX_BUMPS, MAX_BLOCKS = 0.04, 0.03      # m
MAX_ROCKS = 0.05                        # m, the tallest rock of a "rocky" course (the gravel field)
ROCKY = 4                               # precomputed rock fields per environment
START = 0.35                # m ahead of the robot: flat up to here
OVERLAYS = 16               # precomputed bump and block patches (each) per environment


class Course:
    max_deg, max_rough_deg, max_bumps, max_blocks = MAX_DEG, MAX_ROUGH_DEG, MAX_BUMPS, MAX_BLOCKS
    max_rocks = MAX_ROCKS
    kinds = KINDS                       # drawn from at random; "rocky" can also be asked for by name

    def __init__(self, model, seed):
        self.model = model
        self.x = terrain.SLOPE_X0 + np.linspace(0, terrain.SLOPE_LENGTH, model.hfield_ncol[0])
        self.y = np.linspace(-terrain.SLOPE_WIDTH / 2, terrain.SLOPE_WIDTH / 2, model.hfield_nrow[0])
        self.seed, self.rocks = seed, []
        rng = np.random.default_rng(seed)
        self.overlays = []
        for i in range(2 * OVERLAYS):
            make, top = (vm.rough_heights, self.max_bumps) if i < OVERLAYS else (vm.blocks_heights, self.max_blocks)
            h = make(float(rng.uniform(0.01, top)), int(rng.integers(2**31)), terrain.SLOPE_LENGTH)
            h = h * np.clip((self.x - START) / 0.08, 0, 1)          # the start stays flat
            self.overlays.append(h)

    def lay(self, kind, rng):
        """Put a new course of `kind` into the model."""
        rough = kind.startswith("rough")
        most = self.max_rough_deg if rough else self.max_deg
        x = self.x
        if kind.endswith(("incline", "decline")):
            sign = 1.0 if kind.endswith("incline") else -1.0
            if kind.startswith("curved"):       # the angle changes every 60 cm, between 0 and most
                knots = np.arange(START, x[-1] + 0.6, 0.6)
                deg = sign * np.interp(x, knots, rng.uniform(0, most, len(knots)))
            else:
                deg = np.full_like(x, sign * rng.uniform(3.0, most))
        elif kind == "hills":                   # up and down
            knots = np.arange(START, x[-1] + 0.6, 0.6)
            deg = np.interp(x, knots, rng.uniform(-most, most, len(knots)))
        else:
            deg = np.zeros_like(x)
        deg = deg * np.clip((x - START) / 0.15, 0, 1)
        dx = x[1] - x[0]
        self.profile = BASE + np.cumsum(np.tan(np.radians(deg))) * dx
        self.grade = np.tan(np.radians(deg))
        self.heights = np.tile(self.profile, (len(self.y), 1))
        if rough:
            self.heights = self.heights + self.overlays[int(rng.integers(len(self.overlays)))]
        if kind == "rocky":             # a field of pebbles, stones and rocks on level ground
            self.heights = self.heights + self._rock_fields()[int(rng.integers(ROCKY))]
        terrain.lay(self.model, self.heights)

    def _rock_fields(self):
        """model.py's gravel field (flat where the robot starts), resampled onto this patch."""
        if not self.rocks:
            size = vm.GRAVEL_SIZE
            rng = np.random.default_rng(self.seed + 1)
            c = None
            for _ in range(ROCKY):
                h = vm.gravel_heights(float(rng.uniform(0.02, self.max_rocks)), int(rng.integers(2**31)))
                c = np.linspace(-size / 2, size / 2, len(h))
                edge = size / 2 - 0.1           # short of the field's faded rim
                along = np.abs((self.x + edge) % (4 * edge) - 2 * edge) * -1 + edge     # back and forth
                at = lambda v: np.clip(np.searchsorted(c, v), 0, len(c) - 1)
                self.rocks.append(h[np.ix_(at(self.y), at(along))])
        return self.rocks

    def height(self, x, y):
        """Ground height (m) under (x, y)."""
        row = int(np.clip(round((y - self.y[0]) / (self.y[1] - self.y[0])), 0, len(self.y) - 1))
        return float(np.interp(x, self.x, self.heights[row]))

    def normal(self, x):
        """Upward normal of the underlying slope (not the bumps) across the robot's footprint."""
        slope = float(np.mean(np.interp(np.linspace(x - 0.25, x + 0.25, 11), self.x, self.grade)))
        n = np.array([-slope, 0.0, 1.0])
        return n / np.linalg.norm(n)


class Extreme(Course):
    """The same kinds, drawn up to far steeper and bumpier ground.  Every episode still draws its
    angle and bump height from the whole range, so easy ground stays in the mix."""
    max_deg, max_rough_deg, max_bumps, max_blocks = 35.0, 30.0, 0.08, 0.07
    max_rocks = 0.08
    kinds = KINDS + ("rocky",)
