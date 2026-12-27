"""The walking task as a Gymnasium environment: flat ground, 50 Hz, 10 s episodes."""
import math
from collections import deque
import gymnasium as gym
import numpy as np
from venom import sim
from .actions import ACTIONS
from .observations import OBSERVATIONS
from .rewards import REWARDS

DT = 0.02                   # s per control step
FALL_TILT = math.radians(45)
SPEED_WINDOW = 25           # steps (0.5 s): per-step speed is so noisy that shaking in place would score


class VenomWalkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, action="joints", observation="clock", reward="simple", history=3,
                 clock_period=1.0, episode_s=10.0, quality="fast", record=None):
        # record="file.mp4" films the episode (needs the slower SimWorld)
        if record:
            self.world = sim.SimWorld(record=record, quality="accurate")
        else:
            self.world = sim.Physics(quality=quality)
        self.robot, _ = sim.make_robot(self.world)
        self.action_type = ACTIONS[action](self.robot)
        self.observe = OBSERVATIONS[observation]
        self.reward_fn = REWARDS[reward]
        self.history, self.clock_period = history, clock_period
        self.max_steps = int(round(episode_s / DT))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self.reset()[0].shape, np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.world.reset(seed=int(self.np_random.integers(2**31)))
        self.robot.reset()
        self.world.snap_to_ctrl()
        self.world.advance(0.3)                     # settle
        self.action_type.reset()
        self.steps, self.t = 0, 0.0
        self.last_action = self.prev_action = np.zeros(12)
        self.yaw0 = self.world.imu_read()[0]
        self._read_state(first=True)
        self.x0, self.z0 = self.x, self.z
        self.frames = [self.observe(self)] * self.history
        return self._obs(), {}

    def _obs(self):
        return np.concatenate(self.frames).astype(np.float32)

    def _read_state(self, first=False):
        pos, yaw, roll, pitch = self.world.trunk_pose()
        yaw, roll, pitch = map(math.radians, (yaw, roll, pitch))
        if first:
            self.vx = self.vy = self.vz = self.yaw_rate = self.tilt_rate_sq = 0.0
        else:
            self.vz = (pos[2] - self.z) / DT
            self.yaw_rate = math.remainder(yaw - self.yaw, 2 * math.pi) / DT
            self.tilt_rate_sq = ((roll - self.roll) / DT) ** 2 + ((pitch - self.pitch) / DT) ** 2
        self.x, self.y, self.z = map(float, pos)
        if first:
            self.track = deque([(self.x, self.y)], maxlen=SPEED_WINDOW + 1)
        else:
            self.track.append((self.x, self.y))
            span = SPEED_WINDOW * DT                # the robot stood still before the episode
            self.vx, self.vy = (self.x - self.track[0][0]) / span, (self.y - self.track[0][1]) / span
        self.yaw, self.roll, self.pitch = yaw, roll, pitch
        self.tilt = math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch))))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.prev_action, self.last_action = self.last_action, action
        clamps = self.robot.stats["servo_clamps"]
        self.action_type.apply(action)
        self.new_clamps = self.robot.stats["servo_clamps"] - clamps
        self.world.advance(DT)
        self.steps += 1
        self.t = self.steps * DT
        self._read_state()
        self.frames = self.frames[1:] + [self.observe(self)]
        terms = self.reward_fn(self)
        fell = self.tilt > FALL_TILT or self.z < 0.5 * self.z0
        info = {"terms": terms, "distance": self.x - self.x0, "fell": fell}
        return self._obs(), float(sum(terms.values())), fell, self.steps >= self.max_steps, info

    def close(self):
        if hasattr(self.world, "close"):
            self.world.close()
