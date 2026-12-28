"""The walking task as a Gymnasium environment: 10 s episodes on flat or uneven ground (ground.py).

A control step is what a loop on the robot would do: read, decide, write the 12 servos one after
another (write_ms each, with the physics running meanwhile), then wait out the rest of 20 ms.  So
it lasts max(20 ms, 12 x write_ms): 50 Hz with instant writes, about 7 Hz with 12 ms writes."""
import math
from collections import deque
import gymnasium as gym
import numpy as np
from venom import sim
from venom.sim import model as vm
from .actions import ACTIONS
from .observations import OBSERVATIONS
from .rewards import REWARDS
from .ground import make_ground
from .terrain import redraw

DT = 0.02                   # s: the shortest control step
FALL_TILT = math.radians(45)
CONTACT_HEIGHT = 0.003      # m: a foot this close to the flat ground counts as touching it
TORQUE_FREE = 0.5           # N*m: a third of the AX-12A stall torque (Robotis suggests a fifth; hills need more)
SPEED_WINDOW = 0.5          # s: per-step speed is so noisy that shaking in place would score
LIE_KNEE = 60.0             # deg IK: knees folded this far, the legs clear the floor and the belly rests on it
LIE_HEIGHT = 0.043          # m: trunk height lying down
CLEAR = 0.02                # m: the body this far above lying is off the floor.  Higher pays no more
FALL_PENALTY = -30.0        # "nudge" runs: tipping, belly down or self-collision


def open_joint_stops(model):
    """Widen the sim model's yaw and knee stops, which are narrower than the servos' 180 degrees."""
    for j in range(model.njnt):
        name = model.joint(j).name
        if name.startswith(("yaw_", "femur_", "knee_")):
            model.jnt_range[j] = math.radians(-200), math.radians(200)


class VenomWalkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, action="joints", observation="clock", reward="simple", history=3,
                 clock_period=1.0, episode_s=10.0, quality="fast", record=None, target_speed=0.08, free_tilt_deg=0.0,
                 write_ms=0.0, terrain=None, rough=None, slope=None, course=None, start="stand", vary_start=None):
        # record="file.mp4" films the episode (needs the slower SimWorld)
        # The ground, flat unless one of these is given (ground.py):
        #   terrain  one fixed ground, as venom/sim/model.py _terrain_xml, e.g. ("gravel", tallest_m, seed)
        #   rough    (tallest gravel m, tallest blocks m), a different layout each episode
        #   slope    (lowest deg, highest deg) uphill, a new angle each episode
        #   course   "mixed" (a random kind of ground each episode, course.py) or a fixed (kind, seed)
        #   start    "stand", or "lie": the episode begins on the belly, standing up has to be learned
        #            and is paid for (with action="full", a zero action then means stay lying)
        self.lie = start == "lie"
        # "nudge" runs, lying or standing: the servos' whole travel, so self-collision ends the
        # episode, and falls are penalised
        self.strict = action == "nudge"
        # start each episode at another height and leg spread, so no one posture is built in
        self.vary_start = self.strict and not self.lie if vary_start is None else vary_start
        self.ground = make_ground(terrain, rough, slope, course)
        self.record = record
        make = sim.SimWorld if record else sim.Physics
        kwargs = dict(record=record, quality="accurate") if record else dict(quality=quality)
        self.world = self.ground.build(make, **kwargs)
        self.robot, _ = sim.make_robot(self.world)
        if record and self.ground.follow:           # side view that climbs with the robot
            self.world.cam_follow = False
            self.world.cam.distance, self.world.cam.azimuth, self.world.cam.elevation = 1.1, 110, -10
        self.write_s = write_ms / 1000.0
        self.period = max(DT, 12 * self.write_s)    # s per control step
        self.window = max(1, int(round(SPEED_WINDOW / self.period)))     # steps to average speed over
        # foot slip is sampled about every 20 ms, so a long step cannot hide a slide within it
        self._every, self._count = int(round(DT / self.world.dt)), 0
        self._self_hit = self._belly_hit = False
        self._checked = -1.0
        self._vels, self._jerks = deque(maxlen=3), []
        self.jerk_lin = self.jerk_ang = 0.0
        self._last_feet, self._slid = self._feet(), 0.0
        then = self.world.on_substep                # SimWorld films from this hook: keep it
        self._load, self._substeps, self.overload = 0.0, 0, 0.0
        def on_substep():
            if record and self.ground.follow:
                self.world.cam.lookat[:] = self.world.d.qpos[:3] - (0, 0, 0.05)
            then()
            over = np.maximum(np.abs(self.world.d.actuator_force) - TORQUE_FREE, 0.0) / TORQUE_FREE
            self._load += float(np.mean(over ** 2))
            self._substeps += 1
            self._sample_feet()
        self.world.on_substep = on_substep
        self.action_type = ACTIONS[action](self.robot)
        self.action_type.period = self.period
        self.jerk_scale = getattr(self.action_type, "jerk_scale", 1.0)
        if self.strict:
            open_joint_stops(self.world.m)          # the servo's travel is the only stop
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
        base = self.ground.new_episode(self.np_random)      # height of the ground at the start
        if self.record and self.ground.changes:
            redraw(self.world)
        self.world.reset(seed=int(self.np_random.integers(2**31)), height=vm.START_Z + base)
        self.world.WRITE_LATENCY = 0.0              # standing up before the episode takes no time
        self.robot.reset()
        self.world.snap_to_ctrl(vm.START_Z + base)
        if self.lie:
            pose = self.robot.commanded_angles()
            pose[:, 2] = LIE_KNEE
            self.robot.set_joint_targets(pose)
            self.world.snap_to_ctrl(base + LIE_HEIGHT + 0.01)
        if self.strict:
            self.action_type.nominal = None
            if self.vary_start:
                self.action_type.nominal = self.robot.commanded_angles()
                self._vary_pose(base)
        self.world.advance(0.3)                     # settle
        self._vels.clear()
        self.action_type.reset()
        self.world.WRITE_LATENCY = self.write_s
        self.steps, self.t = 0, 0.0
        self.last_action = self.prev_action = np.zeros(12)
        self.yaw0 = self.world.imu_read()[0]
        self._read_state(first=True)
        self.x0, self.z0 = self.x, self.clearance
        self.frames = [self.observe(self)] * self.history
        return self._obs(), {}

    def _vary_pose(self, base):
        """Another standing pose: feet 0.55 to 1.2 of the usual depth and 0.8 to 1.3 of the usual
        reach, set down on the ground.  A pose that would touch itself or the belly is redrawn."""
        nominal = self.action_type.nominal
        c = self.robot.cfg.creep
        guard = getattr(self.action_type, "guard", None)
        for _ in range(20):
            depth, reach = self.np_random.uniform(0.55, 1.2), self.np_random.uniform(0.8, 1.3)
            self.robot.set_joint_targets(nominal)
            ok = self.robot.set_foot_targets([(c.default_x * reach, y * reach, c.default_z * depth)
                                              for y in self.robot.footY])
            pose = self.robot.commanded_angles()
            if not all(ok) or (guard is not None and guard.touching(pose)):
                continue
            self.world.snap_to_ctrl(base + 0.3)
            drop = float(self._feet()[:, 2].min()) - base
            if 0.3 - drop < LIE_HEIGHT + CLEAR:          # too low: the belly would be down
                continue
            self.world.snap_to_ctrl(base + 0.3 - drop + 0.002)
            return
        self.robot.set_joint_targets(nominal)
        self.world.snap_to_ctrl(vm.START_Z + base)

    def _feet(self):
        """Each foot's position (m), z being the height of its underside above the flat ground."""
        model, ids = self.world.m, self.world._foot_geoms
        feet = self.world.d.geom_xpos[ids].copy()
        feet[:, 2] -= model.geom_size[ids, 0]
        return feet

    def _touching(self, feet):
        """Which feet are on the ground: by height on the flat, by the sim's contacts on uneven ground."""
        if not self.ground.uneven:
            return feet[:, 2] < CONTACT_HEIGHT
        d = self.world.d
        return np.isin(self.world._foot_geoms, d.contact.geom[:d.ncon])

    def _sample_feet(self):
        """Add up how far touching feet moved, every `_every` physics steps."""
        self._count += 1
        if self._count < self._every:
            return
        self._count = 0
        if self.strict:
            self._check_self_hit()
            self._belly_hit |= self._resting_on()[0]
            self._vels.append(self.world.d.qvel[:6].copy())      # the body: linear, then angular
            if len(self._vels) == 3:
                jerk = (self._vels[2] - 2 * self._vels[1] + self._vels[0]) / DT ** 2
                self._jerks.append((np.linalg.norm(jerk[:3]), np.linalg.norm(jerk[3:])))
        feet = self._feet()
        moved = np.linalg.norm(feet[:, :2] - self._last_feet[:, :2], axis=1)
        self._slid += float(moved[self._touching(feet)].sum())
        self._last_feet = feet

    def _resting_on(self):
        """(does the body touch the ground, does any leg part other than a foot)."""
        d, model = self.world.d, self.world.m
        geoms = np.unique(d.contact.geom[:d.ncon])
        parts = geoms[model.geom_bodyid[geoms] != 0]                 # the robot's, not the ground's
        body = model.geom_bodyid[parts] == self.world._trunk
        return bool(body.any()), bool((~body & ~np.isin(parts, self.world._foot_geoms)).any())

    def _check_self_hit(self):
        """Do the joints, where they really are, have parts overlapping?  Looked at every 20 ms."""
        guard = getattr(getattr(self, "action_type", None), "guard", None)
        if guard is not None and not self._self_hit and self.world.d.time != self._checked:
            self._checked = self.world.d.time           # once per instant
            self._self_hit = guard.penetrating(self.world.d.qpos)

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
        self.clearance = self.z - self.ground.height(self.x, self.y)     # above the ground here
        normal = self.ground.normal(self.x)
        if normal is None:
            lean = math.cos(roll) * math.cos(pitch)
        else:                                       # lean against the slope here, not the horizontal
            lean = float(self.world.d.xmat[self.world._trunk].reshape(3, 3)[:, 2] @ normal)
        self.tilt = math.acos(max(-1.0, min(1.0, lean)))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        clamps = self.robot.stats["servo_clamps"]
        blocked = getattr(self.action_type, "blocked", 0)
        self._last_feet, self._slid, self._count = self._feet(), 0.0, 0
        start = self.world.d.time
        self._load, self._substeps = 0.0, 0
        self._self_hit = self._belly_hit = False
        self._checked = -1.0
        self._jerks = []
        sent = self.action_type.apply(action)       # writes the servos: takes 12 x write_ms
        self.prev_action, self.last_action = self.last_action, action if sent is None else sent
        self.new_collisions = getattr(self.action_type, "blocked", 0) - blocked
        self.new_clamps = self.robot.stats["servo_clamps"] - clamps
        rest = self.period - (self.world.d.time - start)
        if rest > self.world.dt / 2:
            self.world.advance(rest)
        self.foot_slip = self._slid / self.period   # m/s, summed over touching feet
        self.overload = self._load / max(self._substeps, 1)    # servo torque above TORQUE_FREE, squared
        self.jerk_lin, self.jerk_ang = np.mean(self._jerks, axis=0) if self._jerks else (0.0, 0.0)
        self.steps += 1
        self.t = self.steps * self.period
        self._read_state()
        self.frames = self.frames[1:] + [self.observe(self)]
        terms = self.reward_fn(self)
        body_down, leg_down = self._resting_on()
        self._belly_hit |= body_down
        if self.lie:        # up: belly off the floor, on the feet alone.  The height is the robot's choice
            up = min(max((self.clearance - LIE_HEIGHT) / CLEAR, 0.0), 1.0) * (0.25 if body_down else 0.5 if leg_down else 1.0)
            if terms.get("speed", 0.0) > 0:         # sliding on the belly should not pay
                terms["speed"] *= up
            terms["up"] = up
        fall_tilt = FALL_TILT + self.ground.fall_lean
        if self.strict:     # no height rule: as low as it likes, but the body never on the ground
            fell = self.tilt > fall_tilt or (self._belly_hit and not self.lie)     # lying starts on it
        else:
            fell = self.tilt > fall_tilt or self.clearance < 0.5 * self.z0
        # parts overlapping in the measured pose, despite the guard on the commands: episode over
        if self.strict:
            self._check_self_hit()
        self_hit = self._self_hit
        fell = fell or self_hit
        if self_hit:
            terms["self_hit"] = -5.0                # on top of the fall
        if self.strict and fell:       # more than any run of penalties costs, so falling is never a way out
            terms["fall"] = FALL_PENALTY
        info = {"terms": terms, "distance": self.x - self.x0, "fell": fell, "self_hit": self_hit}
        return self._obs(), float(sum(terms.values())), fell, self.steps >= self.max_steps, info

    def close(self):
        if hasattr(self.world, "close"):
            self.world.close()
