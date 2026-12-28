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
STRICT_MARGIN = 0.004               # m: room a command must leave, so servo sag does not use it up
PATH_STEP = 5.0                     # deg: how finely the sweep to a new command is checked


class SelfCollision:
    def __init__(self, model, stand, strict=False):
        """stand: a pose known to be fine (IK deg, 4 x 3).  Parts already touching there are
        joined by design (brackets, horns), so those pairs are never reported."""
        # strict: also each shin against its own thigh, and STRICT_MARGIN for commands
        self.m, self.d = model, mujoco.MjData(model)
        self.margin = STRICT_MARGIN if strict else MARGIN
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
                 if self._can_touch(la, na, lb, nb) or (strict and na and na == nb and {la, lb} == {"femur", "tibia"})]
        self.pairs = np.array(pairs)
        self.rbound = model.geom_rbound[self.pairs].sum(1)
        # each part's box in its own frame, for a cheap test before the exact distance
        self.centre, self.half = model.geom_aabb[:, :3].copy(), model.geom_aabb[:, 3:].copy()
        links = [(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "world").partition("_")[2] for b in model.geom_bodyid]
        self.of_leg = np.array([[vm.LEG_NAMES[l] in (links[a], links[b]) for a, b in self.pairs] for l in range(4)])
        # pairs joined by design touch at `stand`; for the measured pose they are those that overlap
        self.joined = np.zeros(len(self.pairs), bool)
        self.joined[self._hits(stand, 0.0, self.joined)] = True
        self.ignored = np.zeros(len(self.pairs), bool)
        self.ignored[self._hits(stand, self.margin, self.ignored)] = True

    @staticmethod
    def _can_touch(link_a, leg_a, link_b, leg_b):
        if leg_a and leg_b:         # two legs: anything; one leg: only the shin against the hip
            return leg_a != leg_b or {link_a, link_b} == {"hip", "tibia"}
        other = link_a if leg_a else link_b
        return (leg_a or leg_b) is not None and other != "hip"      # the hip is mounted on the body

    def touching(self, angles):
        """Indices of the part pairs closer than the margin at this pose (IK deg, 4 x 3)."""
        return self._hits(angles, self.margin, self.ignored)

    def sweeps(self, start, end, leg=None):
        """True if anything touches on the way from one command to the next, all servos turning at
        the same speed, so those with less far to go arrive first."""
        # leg: only this one moves, from a pose already clear, so only its pairs can change
        move = end - start
        reach = np.abs(move).max()
        n = max(1, int(math.ceil(reach / PATH_STEP)))
        skip = self.ignored if leg is None else self.ignored | ~self.of_leg[leg]
        return any(self._hits(start + np.clip(move, -reach * k / n, reach * k / n), self.margin, skip, first=True)
                   for k in range(1, n + 1))

    def penetrating(self, qpos):
        """True if parts overlap at the pose the joints are really in (the model's qpos)."""
        q = self.d.qpos
        q[:] = qpos
        q[:7] = 0, 0, 1, 1, 0, 0, 0
        return bool(self._gaps(0.0, self.joined, first=True))

    def _hits(self, angles, margin, skip, first=False):
        q = self.d.qpos
        q[:7] = 0, 0, 1, 1, 0, 0, 0                                # well clear of the floor
        for leg in range(4):
            for j in range(3):
                q[self.adr[leg][j]] = math.radians(angles[leg][j] + calibration.JOINT_OFFSET[j])
        return self._gaps(margin, skip, first)

    def _boxes_near(self, i, margin):
        """Of the pairs `i`, those whose boxes are within the margin along all six face directions.
        The others cannot be closer than the margin, so their exact distance need not be found."""
        a, b = self.pairs[i, 0], self.pairs[i, 1]
        ra = self.d.geom_xmat[a].reshape(-1, 3, 3)
        rb = self.d.geom_xmat[b].reshape(-1, 3, 3)
        between = (self.d.geom_xpos[b] + np.einsum("nij,nj->ni", rb, self.centre[b])
                   - self.d.geom_xpos[a] - np.einsum("nij,nj->ni", ra, self.centre[a]))
        cos = np.abs(np.matmul(ra.transpose(0, 2, 1), rb))           # a's axes against b's
        gap_a = np.abs(np.einsum("nij,ni->nj", ra, between)) - self.half[a] - np.einsum("nij,nj->ni", cos, self.half[b])
        gap_b = np.abs(np.einsum("nij,ni->nj", rb, between)) - self.half[b] - np.einsum("nij,ni->nj", cos, self.half[a])
        return i[np.maximum(gap_a.max(1), gap_b.max(1)) <= margin + 1e-6]

    def _gaps(self, margin, skip, first=False):
        mujoco.mj_kinematics(self.m, self.d)
        p = self.d.geom_xpos
        gap = np.linalg.norm(p[self.pairs[:, 0]] - p[self.pairs[:, 1]], axis=1)
        hits = []
        near = np.nonzero((gap < self.rbound + margin) & ~skip)[0]      # bounding spheres first: cheap
        for i in self._boxes_near(near, margin) if len(near) else near:  # then boxes
            a, b = self.pairs[i]
            if mujoco.mj_geomDistance(self.m, self.d, int(a), int(b), max(margin, 1e-4), None) < margin:
                hits.append(i)
                if first:
                    break
        return hits
