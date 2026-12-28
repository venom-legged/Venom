"""The walking task as a Gymnasium environment: flat ground, 10 s episodes.

A control step is what a loop on the robot would do: read, decide, write the 12 servos one after
another (write_ms each, with the physics running meanwhile), then wait out the rest of 20 ms.  So
it lasts max(20 ms, 12 x write_ms): 50 Hz with instant writes, about 7 Hz with 12 ms writes."""
import math
from collections import deque
import gymnasium as gym
import numpy as np
from venom import sim
from venom.sim import model as vm
from . import course as courses
from . import terrain as rough_ground
from .actions import ACTIONS
from .observations import OBSERVATIONS
from .rewards import REWARDS

DT = 0.02                   # s: the shortest control step
FALL_TILT = math.radians(45)
CONTACT_HEIGHT = 0.003      # m: a foot this close to the flat ground counts as touching it
TORQUE_FREE = 0.5           # N*m: a third of the AX-12A stall torque (Robotis suggests a fifth; hills need more)
SPEED_WINDOW = 0.5          # s: per-step speed is so noisy that shaking in place would score


class VenomWalkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, action="joints", observation="clock", reward="simple", history=3,
                 clock_period=1.0, episode_s=10.0, quality="fast", record=None, target_speed=0.08, free_tilt_deg=0.0,
                 write_ms=0.0, terrain=None, rough=None, slope=None, course=None):
        # record="file.mp4" films the episode (needs the slower SimWorld)
        # terrain: one fixed ground, as venom/sim/model.py _terrain_xml, e.g. ("gravel", tallest_m, seed)
        # rough: (tallest gravel m, tallest blocks m), a different layout each episode (terrain.py);
        # ignored if a fixed terrain is given
        # slope: (lowest deg, highest deg) uphill, a new angle each episode (terrain.slope)
        self.layouts, self.slope = None, slope
        # course: "mixed" (a random kind of ground each episode, course.py) or a fixed (kind, seed)
        self.course_arg, self.course = course, None
        if course:
            slope, self.slope = None, None
        if slope or course:
            terrain, rough = None, None             # built by terrain.slope_world below
        elif rough and terrain is None:
            terrain = ("gravel", max(rough), 0)
        else:
            rough = None
        self.uneven = terrain is not None
        self.record = record
        make = sim.SimWorld if record else sim.Physics
        kwargs = dict(record=record, quality="accurate") if record else dict(quality=quality)
        if slope or course:
            self.world = rough_ground.slope_world(make, top=courses.TOP if course else rough_ground.SLOPE_TOP, **kwargs)
            self.uneven = True
        else:
            self.world = make(terrain=terrain, **kwargs)
        self.robot, _ = sim.make_robot(self.world)
        if course:
            self.course = courses.Course(self.world.m, int(np.random.default_rng().integers(2**31))
                                         if course == "mixed" else 1)
        if record and course:
            self.world.m.light_pos[:, 2] += courses.BASE    # the lamps were below the raised ground
        if record and (slope or course):
            self.world.cam_follow = False
            self.world.cam.distance, self.world.cam.azimuth, self.world.cam.elevation = 1.1, 110, -10
        self.write_s = write_ms / 1000.0
        self.period = max(DT, 12 * self.write_s)    # s per control step
        self.window = max(1, int(round(SPEED_WINDOW / self.period)))     # steps to average speed over
        # foot slip is sampled about every 20 ms, so a long step cannot hide a slide within it
        self._every, self._count = int(round(DT / self.world.dt)), 0
        self._last_feet, self._slid = self._feet(), 0.0
        then = self.world.on_substep                # SimWorld films from this hook: keep it
        self._load, self._substeps, self.overload = 0.0, 0, 0.0
        def on_substep():
            if record and (self.slope or self.course):     # side view that climbs with the robot
                self.world.cam.lookat[:] = self.world.d.qpos[:3] - (0, 0, 0.05)
            then()
            over = np.maximum(np.abs(self.world.d.actuator_force) - TORQUE_FREE, 0.0) / TORQUE_FREE
            self._load += float(np.mean(over ** 2))
            self._substeps += 1
            self._sample_feet()
        self.world.on_substep = on_substep
        if rough:
            self.layouts = rough_ground.pool(*rough, np.random.default_rng())
        self.action_type = ACTIONS[action](self.robot)
        self.observe = OBSERVATIONS[observation]
        self.reward_fn = REWARDS[reward]
        self.history, self.clock_period = history, clock_period
        self.free_tilt = math.radians(free_tilt_deg)      # lean up to this costs nothing
        self.target_speed = target_speed            # m/s forward, for the reward
        self.max_steps = int(round(episode_s / self.period))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self.reset()[0].shape, np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.layouts:
            rough_ground.lay(self.world.m, self.layouts[int(self.np_random.integers(len(self.layouts)))])
        if self.slope:
            self.slope_deg = float(self.np_random.uniform(*self.slope))
            rough_ground.slope(self.world.m, self.slope_deg)
        base = 0.0                                  # height of the ground at the start
        if self.course:
            if self.course_arg == "mixed":
                self.kind = courses.KINDS[int(self.np_random.integers(len(courses.KINDS)))]
                self.course.lay(self.kind, self.np_random)
            else:
                self.kind, seed_ = self.course_arg
                rng = np.random.default_rng(seed_)
                self.course.overlays = courses.Course(self.world.m, seed_).overlays if self.kind.startswith("rough") else self.course.overlays
                self.course.lay(self.kind, rng)
            base = courses.BASE
        if self.record and (self.slope or self.layouts or self.course):
            rough_ground.redraw(self.world)
        self.world.reset(seed=int(self.np_random.integers(2**31)), height=vm.START_Z + base)
        self.world.WRITE_LATENCY = 0.0              # standing up before the episode takes no time
        self.robot.reset()
        self.world.snap_to_ctrl(vm.START_Z + base)
        self.world.advance(0.3)                     # settle
        self.action_type.reset()
        self.world.WRITE_LATENCY = self.write_s
        self.steps, self.t = 0, 0.0
        self.last_action = self.prev_action = np.zeros(12)
        self.yaw0 = self.world.imu_read()[0]
        self._read_state(first=True)
        self.x0, self.z0 = self.x, self.clearance
        self.frames = [self.observe(self)] * self.history
        return self._obs(), {}

    def _feet(self):
        """Each foot's position (m), z being the height of its underside above the flat ground."""
        model, ids = self.world.m, self.world._foot_geoms
        feet = self.world.d.geom_xpos[ids].copy()
        feet[:, 2] -= model.geom_size[ids, 0]
        return feet

    def _touching(self, feet):
        """Which feet are on the ground: by height on the flat, by the sim's contacts on uneven ground."""
        if not self.uneven:
            return feet[:, 2] < CONTACT_HEIGHT
        d = self.world.d
        return np.isin(self.world._foot_geoms, d.contact.geom[:d.ncon])

    def _sample_feet(self):
        """Add up how far touching feet moved, every `_every` physics steps."""
        self._count += 1
        if self._count < self._every:
            return
        self._count = 0
        feet = self._feet()
        moved = np.linalg.norm(feet[:, :2] - self._last_feet[:, :2], axis=1)
        self._slid += float(moved[self._touching(feet)].sum())
        self._last_feet = feet

    def _obs(self):
        return np.concatenate(self.frames).astype(np.float32)

    def _read_state(self, first=False):
        pos, yaw, roll, pitch = self.world.trunk_pose()
        yaw, roll, pitch = map(math.radians, (yaw, roll, pitch))
        if first:
            self.vx = self.vy = self.vz = self.yaw_rate = self.tilt_rate_sq = 0.0
        else:
            self.vz = (pos[2] - self.z) / self.period
            self.yaw_rate = math.remainder(yaw - self.yaw, 2 * math.pi) / self.period
            self.tilt_rate_sq = ((roll - self.roll) / self.period) ** 2 + ((pitch - self.pitch) / self.period) ** 2
        self.x, self.y, self.z = map(float, pos)
        if first:
            self.track = deque([(self.x, self.y)], maxlen=self.window + 1)
        else:
            self.track.append((self.x, self.y))
            span = self.window * self.period        # the robot stood still before the episode
            self.vx, self.vy = (self.x - self.track[0][0]) / span, (self.y - self.track[0][1]) / span
        self.yaw, self.roll, self.pitch = yaw, roll, pitch
        self.clearance = self.z
        self.tilt = math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch))))
        if self.course:                             # height above, and lean against, the ground here
            self.clearance = self.z - self.course.height(self.x, self.y)
            up = self.world.d.xmat[self.world._trunk].reshape(3, 3)[:, 2]
            self.tilt = math.acos(max(-1.0, min(1.0, float(up @ self.course.normal(self.x)))))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        clamps = self.robot.stats["servo_clamps"]
        blocked = getattr(self.action_type, "blocked", 0)
        self._last_feet, self._slid, self._count = self._feet(), 0.0, 0
        start = self.world.d.time
        self._load, self._substeps = 0.0, 0
        sent = self.action_type.apply(action)       # writes the servos: takes 12 x write_ms
        self.prev_action, self.last_action = self.last_action, action if sent is None else sent
        self.new_collisions = getattr(self.action_type, "blocked", 0) - blocked
        self.new_clamps = self.robot.stats["servo_clamps"] - clamps
        rest = self.period - (self.world.d.time - start)
        if rest > self.world.dt / 2:
            self.world.advance(rest)
        self.foot_slip = self._slid / self.period   # m/s, summed over touching feet
        self.overload = self._load / max(self._substeps, 1)    # servo torque above TORQUE_FREE, squared
        self.steps += 1
        self.t = self.steps * self.period
        self._read_state()
        self.frames = self.frames[1:] + [self.observe(self)]
        terms = self.reward_fn(self)
        fall_tilt = FALL_TILT + (math.radians(self.slope_deg) if self.slope else 0.0)   # the body pitches with a hill
        fell = self.tilt > fall_tilt or self.clearance < 0.5 * self.z0
        info = {"terms": terms, "distance": self.x - self.x0, "fell": fell}
        return self._obs(), float(sum(terms.values())), fell, self.steps >= self.max_steps, info

    def close(self):
        if hasattr(self.world, "close"):
            self.world.close()
