"""Franka Panda + three coloured cubes in PyBullet.

Environment, scripted expert and camera for the mini-VLA example.
Actions are end-effector deltas (dx, dy, dz) in metres plus a gripper
command (1 = close, 0 = open). The expert is a feedback controller, so it
can label the correct action from ANY state (used for noise-injected demos).
"""
import numpy as np
import pybullet as p
import pybullet_data

COLOURS = {"red": [0.9, 0.1, 0.1, 1], "green": [0.1, 0.75, 0.2, 1], "blue": [0.15, 0.3, 0.95, 1]}
NAMES = list(COLOURS)
TABLE_Z = 0.0
CUBE = 0.04                      # 4 cm cubes
MAX_STEP = 0.02                  # max 2 cm per control step
EE_LINK = 11
ARM = list(range(7))
FINGERS = [9, 10]
HOME = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]
DOWN = p.getQuaternionFromEuler([np.pi, 0, 0]) if False else None

# --- instruction templates (several paraphrases per colour) ---------------
TEMPLATES = ["pick up the {c} cube", "grab the {c} block", "lift the {c} cube",
             "please pick the {c} one", "get the {c} cube"]
HELD_OUT_TEMPLATE = "could you raise the {c} box"   # never seen in training


class PandaCubes:
    def __init__(self, gui=False, img=64, seed=0):
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.rng = np.random.default_rng(seed)
        self.img = img
        self.down = p.getQuaternionFromEuler([np.pi, 0, 0])
        self._build()
        self.view = p.computeViewMatrix([0.92, 0.0, 0.62], [0.47, 0.0, 0.05], [0, 0, 1])
        self.proj = p.computeProjectionMatrixFOV(55, 1.0, 0.05, 3.0)

    def _build(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1 / 240)
        p.loadURDF("plane.urdf", [0, 0, -0.63])
        p.loadURDF("table/table.urdf", [0.5, 0, -0.63], p.getQuaternionFromEuler([0, 0, np.pi / 2]))
        self.robot = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)
        for j in FINGERS:
            p.changeDynamics(self.robot, j, lateralFriction=2.0, spinningFriction=0.01)
        self.cubes = {}
        for n, rgba in COLOURS.items():
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE / 2] * 3)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE / 2] * 3, rgbaColor=rgba)
            b = p.createMultiBody(0.05, col, vis, [0.5, 0, CUBE / 2])
            p.changeDynamics(b, -1, lateralFriction=1.5)
            self.cubes[n] = b

    # ------------------------------------------------------------------
    def reset(self, target=None, template=None):
        for i, q in enumerate(HOME):
            p.resetJointState(self.robot, i, q)
        for j in FINGERS:
            p.resetJointState(self.robot, j, 0.04)
        # random, non-overlapping cube positions in the workspace
        pts = []
        while len(pts) < 3:
            q = np.array([self.rng.uniform(0.38, 0.62), self.rng.uniform(-0.2, 0.2)])
            if all(np.linalg.norm(q - r) > 0.09 for r in pts):
                pts.append(q)
        for n, q in zip(NAMES, pts):
            yaw = self.rng.uniform(-0.4, 0.4)
            p.resetBasePositionAndOrientation(self.cubes[n], [q[0], q[1], CUBE / 2],
                                              p.getQuaternionFromEuler([0, 0, yaw]))
        self.target = target or self.rng.choice(NAMES)
        tpl = template or self.rng.choice(TEMPLATES)
        self.instruction = tpl.format(c=self.target)
        self.grip_cmd = 0.0
        self.t = 0
        self.ee_goal = np.array(self.ee_pos())
        for _ in range(30):
            self._hold()
            p.stepSimulation()
        return self.obs()

    def ee_pos(self):
        return np.array(p.getLinkState(self.robot, EE_LINK)[4])

    def finger_open(self):
        return sum(p.getJointState(self.robot, j)[0] for j in FINGERS)

    def cube_pos(self, n):
        return np.array(p.getBasePositionAndOrientation(self.cubes[n])[0])

    def state(self):
        return np.concatenate([self.ee_pos(), [self.finger_open() / 0.08]]).astype(np.float32)

    def camera(self, size=None, view=None):
        s = size or self.img
        _, _, rgb, _, _ = p.getCameraImage(s, s, view or self.view, self.proj,
                                           renderer=p.ER_TINY_RENDERER)
        return np.asarray(rgb, np.uint8).reshape(s, s, 4)[:, :, :3]

    def wrist_camera(self, size=None):
        s = size or self.img
        ee = self.ee_pos()
        view = p.computeViewMatrix(ee + np.array([0.07, 0.0, 0.10]), ee + np.array([0.0, 0.0, -0.06]), [-1, 0, 0])
        proj = p.computeProjectionMatrixFOV(75, 1.0, 0.01, 1.5)
        _, _, rgb, _, _ = p.getCameraImage(s, s, view, proj, renderer=p.ER_TINY_RENDERER)
        return np.asarray(rgb, np.uint8).reshape(s, s, 4)[:, :, :3]

    def obs(self):
        return {"image": self.camera(), "wrist": self.wrist_camera(), "state": self.state(),
                "instruction": self.instruction}

    def _hold(self):
        q = p.calculateInverseKinematics(self.robot, EE_LINK, self.ee_goal, self.down,
                                         maxNumIterations=50)
        p.setJointMotorControlArray(self.robot, ARM, p.POSITION_CONTROL, q[:7],
                                    forces=[200] * 7)
        w = 0.0 if self.grip_cmd > 0.5 else 0.04
        p.setJointMotorControlArray(self.robot, FINGERS, p.POSITION_CONTROL, [w, w],
                                    forces=[60, 60])

    def step(self, action):
        d = np.clip(np.asarray(action[:3], float), -MAX_STEP, MAX_STEP)
        self.ee_goal = np.clip(self.ee_goal + d, [0.25, -0.35, 0.015], [0.75, 0.35, 0.45])
        self.grip_cmd = float(action[3] > 0.5)
        for _ in range(12):
            self._hold()
            p.stepSimulation()
        self.t += 1
        return self.obs()

    # ------------------------------------------------------------------
    def success(self):
        lifted = {n: self.cube_pos(n)[2] > 0.10 for n in NAMES}
        return lifted[self.target] and sum(lifted.values()) == 1

    def wrong_pick(self):
        return any(self.cube_pos(n)[2] > 0.10 for n in NAMES if n != self.target)

    def expert(self):
        """Feedback expert: correct action from the current state."""
        ee = self.ee_pos()
        c = self.cube_pos(self.target)
        grasp_z = c[2] + 0.005
        above = np.array([c[0], c[1], 0.20])
        closed = self.grip_cmd > 0.5
        fo = self.finger_open()
        if closed and fo > 0.015:                                   # holding something
            goal, grip = np.array([ee[0], ee[1], 0.32]), 1.0       # lift
        elif closed:                                                # closed on nothing
            goal, grip = np.array([ee[0], ee[1], ee[2] + 0.02]), 0.0
        else:
            xy_err = np.linalg.norm(ee[:2] - c[:2])
            # height depends smoothly on how well we are aligned: far -> 20 cm, aligned -> grasp height
            z_goal = grasp_z + 0.18 * np.clip((xy_err - 0.01) / 0.04, 0.0, 1.0)
            goal = np.array([c[0], c[1], z_goal])
            grip = 1.0 if (xy_err < 0.02 and ee[2] - grasp_z < 0.012) else 0.0
        d = np.clip(goal - ee, -MAX_STEP, MAX_STEP)
        return np.concatenate([d, [grip]]).astype(np.float32)
