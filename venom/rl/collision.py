"""Would a commanded pose make the robot's parts touch each other?

The simulator does not collide the robot with itself, so this checks a pose before it is sent,
using the model's physical part shapes (mesh parts as their convex hulls, so it errs on the
cautious side there).  It needs no contact physics and does not change how the sim behaves."""
import math
import mujoco
import numpy as np
from venom.robot import calibration
from venom.sim import model as vm

MARGIN = 0.001                      # m: closer than this counts as touching (the creep gait comes to 1.5 mm)
JOINTS = ("yaw", "femur", "knee")


class SelfCollision:
    def __init__(self, model, stand):
        """stand: a pose known to be fine (IK deg, 4 x 3).  Parts already touching there are
        joined by design (brackets, horns), so those pairs are never reported."""
        self.m, self.d = model, mujoco.MjData(model)
        self.adr = [[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{j}_{leg}")]
                     for j in JOINTS] for leg in vm.LEG_NAMES]
        parts = []                  # (geom, link, leg or None)
        for g in range(model.ngeom):
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "world"
            physical = model.geom_group[g] == 3 or (model.geom_contype[g] and body != "world")
            if physical:
                link, _, leg = body.partition("_")
                parts.append((g, link, leg or None))
        pairs = [(a, b) for i, (a, la, na) in enumerate(parts) for b, lb, nb in parts[i + 1:]
                 if self._can_touch(la, na, lb, nb)]
        self.pairs = np.array(pairs)
        self.reach = model.geom_rbound[self.pairs].sum(1) + MARGIN
        self.ignored = np.zeros(len(self.pairs), bool)
        self.ignored[self.touching(stand)] = True

    @staticmethod
    def _can_touch(link_a, leg_a, link_b, leg_b):
        if leg_a and leg_b:         # two legs: anything; one leg: only the shin against the hip
            return leg_a != leg_b or {link_a, link_b} == {"hip", "tibia"}
        other = link_a if leg_a else link_b
        return (leg_a or leg_b) is not None and other != "hip"      # the hip is mounted on the body

    def touching(self, angles):
        """Indices of the part pairs that touch at this pose (IK deg, 4 x 3)."""
        q = self.d.qpos
        q[:7] = 0, 0, 1, 1, 0, 0, 0                                # well clear of the floor
        for leg in range(4):
            for j in range(3):
                q[self.adr[leg][j]] = math.radians(angles[leg][j] + calibration.JOINT_OFFSET[j])
        mujoco.mj_kinematics(self.m, self.d)
        p = self.d.geom_xpos
        gap = np.linalg.norm(p[self.pairs[:, 0]] - p[self.pairs[:, 1]], axis=1)
        hits = []
        for i in np.nonzero((gap < self.reach) & ~self.ignored)[0]:   # bounding spheres first: cheap
            a, b = self.pairs[i]
            if mujoco.mj_geomDistance(self.m, self.d, int(a), int(b), MARGIN, None) < MARGIN:
                hits.append(i)
        return hits
