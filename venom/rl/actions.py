"""Action types: how 12 numbers in [-1, 1] become commands to the robot.

To add one: write a class with reset() and apply(action), and register it in ACTIONS.  apply()
may return the command actually sent, in units the policy should see as its "previous action"
and the jerk penalty should measure; returning None means the action itself."""
import numpy as np
from venom.robot import calibration
from .collision import SelfCollision


class JointOffsets:
    """Offsets from the standing pose, one per joint.  Zero action = stand still."""
    LIMIT = 0.3                                     # rad

    def __init__(self, robot):
        self.robot = robot

    def reset(self):
        self.stand = self.robot.commanded_angles()  # deg, shape (4, 3)

    def apply(self, action):
        self.robot.set_joint_targets(self.stand + np.degrees(self.LIMIT) * action.reshape(4, 3))


class FootOffsets:
    """Offsets of each foot from its standing position, through the robot's own IK."""
    LIMIT = 3.0                                     # cm, per axis

    def __init__(self, robot):
        self.robot = robot

    def reset(self):
        c = self.robot.cfg.creep
        self.stand = np.array([(c.default_x, y, c.default_z) for y in self.robot.footY], dtype=float)

    def apply(self, action):
        self.robot.set_foot_targets(self.stand + self.LIMIT * action.reshape(4, 3))


class FullRange:
    """Every joint anywhere in its servo's travel: stand + action x 180 deg, clipped to the servo.
    A pose in which parts of the robot would touch is not sent; the previous one is held."""
    SCALE = 180.0                                   # deg
    UNIT = np.degrees(JointOffsets.LIMIT)           # observations and jerk stay in JointOffsets' units

    def __init__(self, robot):
        self.robot, self.guard = robot, None

    def reset(self):
        self.stand = self.robot.commanded_angles()
        servos = [j for leg in self.robot.Legs for j in leg.joints]
        ends = np.array([sorted(calibration.raw_to_ik(r, s.dirVector, s.fixedPoint)
                                for r in (calibration.RAW_MIN, calibration.RAW_MAX)) for s in servos])
        self.low, self.high = ends[:, 0].reshape(4, 3), ends[:, 1].reshape(4, 3)
        self.sent = self.stand
        self.blocked = 0

    def apply(self, action):
        if self.guard is None:
            self.guard = SelfCollision(self.robot.hw.world.m, self.stand)
        wanted = self.stand + self.SCALE * action.reshape(4, 3)
        target = np.clip(wanted, self.low, self.high)
        if self.guard.touching(target):
            self.blocked += 1
        else:
            self.sent = target
            self.robot.set_joint_targets(wanted)    # beyond travel: the servo clips and counts it
        return ((self.sent - self.stand) / self.UNIT).ravel()


ACTIONS = {"joints": JointOffsets, "feet": FootOffsets, "full": FullRange}
