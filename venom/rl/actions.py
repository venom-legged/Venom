"""Action types: how 12 numbers in [-1, 1] become commands to the robot.

To add one: subclass, define reset() and apply(action), and register it in ACTIONS."""
import numpy as np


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


ACTIONS = {"joints": JointOffsets, "feet": FootOffsets}
