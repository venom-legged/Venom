"""What the robot walks on.  The environment talks only to these classes; terrain.py writes the
height fields and course.py makes the course profiles."""
import math
import numpy as np
from . import course as courses
from . import terrain


class Ground:
    """What the robot walks on.  This one is level and never changes.

    build() makes the sim, new_episode() lays the ground and returns its height at the start,
    height() and normal() say where it is under the robot."""
    uneven = False          # feet touch by the sim's contacts, not by their height
    changes = False         # the height field changes between episodes
    follow = False          # video: side view that climbs with the robot

    def __init__(self, terrain=None):
        self.terrain, self.uneven = terrain, terrain is not None
        self.fall_lean = 0.0                        # extra lean (rad) allowed before it counts as a fall

    def build(self, make, **kwargs):
        self.world = make(terrain=self.terrain, **kwargs)
        return self.world

    def new_episode(self, rng):
        return 0.0

    def height(self, x, y):
        return 0.0

    def normal(self, x):
        return None                                 # level: lean is measured against the horizontal


class Rough(Ground):
    """Gravel and blocks, one of POOL layouts each episode."""
    changes = True

    def __init__(self, gravel, blocks):
        super().__init__(("gravel", max(gravel, blocks), 0))
        self.tallest = gravel, blocks

    def build(self, make, **kwargs):
        world = super().build(make, **kwargs)
        self.layouts = terrain.pool(*self.tallest, np.random.default_rng())
        return world

    def new_episode(self, rng):
        terrain.lay(self.world.m, self.layouts[int(rng.integers(len(self.layouts)))])
        return 0.0


class Slope(Ground):
    """Uphill, a new angle each episode.  The body pitches with the hill, so more lean is allowed."""
    changes = follow = True

    def __init__(self, lowest_deg, highest_deg):
        super().__init__()
        self.uneven, self.degrees = True, (lowest_deg, highest_deg)

    def build(self, make, **kwargs):
        self.world = terrain.slope_world(make, **kwargs)
        return self.world

    def new_episode(self, rng):
        deg = float(rng.uniform(*self.degrees))
        terrain.slope(self.world.m, deg)
        self.fall_lean = math.radians(deg)
        return 0.0


class Courses(Ground):
    """The courses of course.py: "mixed" or "extreme" (a random kind each episode) or a fixed (kind, seed)."""
    random = ("mixed", "extreme")
    changes = follow = True

    def __init__(self, which):
        super().__init__()
        self.uneven, self.which = True, which

    def build(self, make, **kwargs):
        self.world = terrain.slope_world(make, top=courses.TOP, **kwargs)
        seed = int(np.random.default_rng().integers(2**31)) if self.which in self.random else self.which[1]
        make_course = courses.Extreme if self.which == "extreme" else courses.Course
        self.course = make_course(self.world.m, seed)
        if kwargs.get("record"):
            self.world.m.light_pos[:, 2] += courses.BASE     # the lamps were below the raised ground
        return self.world

    def new_episode(self, rng):
        if self.which in self.random:
            self.kind = self.course.kinds[int(rng.integers(len(self.course.kinds)))]
        else:                                       # the same ground every episode
            self.kind, rng = self.which[0], np.random.default_rng(self.which[1])
        self.course.lay(self.kind, rng)
        return courses.BASE

    def height(self, x, y):
        return self.course.height(x, y)

    def normal(self, x):
        return self.course.normal(x)


def make_ground(terrain=None, rough=None, slope=None, course=None):
    """The ground for VenomWalkEnv's arguments.  The first given of course, slope, terrain, rough wins."""
    if course:
        return Courses(course)
    if slope:
        return Slope(*slope)
    if rough and terrain is None:
        return Rough(*rough)
    return Ground(terrain)
