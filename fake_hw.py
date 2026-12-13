
"""
PyBullet stand-in for the real Franka Panda + RealSense.

Features:
- Full 3D Franka Panda simulation
- Wrist camera view for MiniVLA
- External camera visualization
- Simulated robot and gripper control

Use --fake to run without physical hardware.
"""

import numpy as np
import pybullet as p
import cv2

from fake_sim import PandaCubes


# ==========================================
# SIMULATION WORLD
# ==========================================

class FakeWorld:

    def __init__(self, cfg, seed=0):

        self.cfg = cfg

        # Enable full PyBullet simulation GUI
        self.env = PandaCubes(gui=True, seed=seed)

        self.env.reset()

        # External camera showing the full robot
        p.resetDebugVisualizerCamera(
            cameraDistance=1.5,
            cameraYaw=45,
            cameraPitch=-35,
            cameraTargetPosition=[0.4, 0, 0.3]
        )

        # Clean simulation window
        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI, 0
        )

        p.configureDebugVisualizer(
            p.COV_ENABLE_RENDERING, 1
        )

        # Initialize robot and wrist camera
        self.robot = FakeRobot(self)
        self.camera = FakeCamera(self)

        print("PyBullet simulation initialized.")
        print("Full robot visualization enabled.")
        print("Wrist camera enabled.")


# ==========================================
# SIMULATED REALSENSE CAMERA
# ==========================================

class FakeCamera:

    def __init__(self, world):

        self.w = world

    def read(self):

        env = self.w.env

        W, H = 320, 240

        if self.w.cfg["camera_mode"] == "wrist":

            ee = env.ee_pos()

            view = p.computeViewMatrix(
                ee + np.array([0.06, 0.0, 0.08]),
                ee + np.array([0.0, 0.0, -0.10]),
                [-1, 0, 0]
            )

            proj = p.computeProjectionMatrixFOV(
                58,
                W / H,
                0.01,
                2.0
            )

        else:

            view = env.view

            proj = p.computeProjectionMatrixFOV(
                50,
                W / H,
                0.05,
                3.0
            )

        _, _, rgb, _, _ = p.getCameraImage(
            W,
            H,
            view,
            proj,
            renderer=p.ER_TINY_RENDERER
        )

        rgb = np.asarray(
            rgb, np.uint8
        ).reshape(H, W, 4)[:, :, :3]

        return cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR
        )

    def close(self):

        pass


# ==========================================
# SIMULATED FRANKA PANDA ROBOT
# ==========================================

class FakeRobot:

    def __init__(self, world):

        self.w = world
        self.cfg = world.cfg

        self.target = None
        self.grip_closed = False

    @property
    def env(self):

        return self.w.env

    # Current end-effector position
    def position(self):

        return self.env.ee_pos().copy()

    # Current gripper width
    def gripper_width(self):

        return float(
            self.env.finger_open()
        )

    # Robot state for MiniVLA
    def state(self):

        return np.concatenate(
            [
                self.position(),
                [self.gripper_width() / 0.08]
            ]
        ).astype(np.float32)

    # Read seven robot joints
    def joints(self):

        return [
            p.getJointState(
                self.env.robot, i
            )[0]
            for i in range(7)
        ]

    # Reset robot and randomize cubes
    def home(self):

        self.env.reset(
            target=getattr(
                self,
                "next_target",
                None
            )
        )

        self.grip_closed = False
        self.target = None

        # Restore external camera after reset
        p.resetDebugVisualizerCamera(
            cameraDistance=1.5,
            cameraYaw=45,
            cameraPitch=-35,
            cameraTargetPosition=[0.4, 0, 0.3]
        )

    # Select target cube
    def set_task(self, colour):

        self.next_target = colour
        self.env.target = colour

    def teaching(self, on):

        pass

    # Start Cartesian control
    def start_cartesian(self):

        self.target = self.position()

        return self.target.copy()

    # Set desired end-effector position
    def set_target(self, pos):

        self.target = np.asarray(pos, float)

    # Update robot simulation
    def tick(self):

        steps = int(
            240 / self.cfg["rate_hz"]
        )

        if self.target is not None:

            self.env.ee_goal = np.clip(
                self.target,
                [0.25, -0.35, 0.015],
                [0.75, 0.35, 0.6]
            )

        self.env.grip_cmd = (
            1.0 if self.grip_closed else 0.0
        )

        for _ in range(steps):

            self.env._hold()

            p.stepSimulation()

    # Close gripper
    def close_gripper(self, wait=False):

        self.grip_closed = True

    # Open gripper
    def open_gripper(self, wait=False):

        self.grip_closed = False

    def gripper_busy(self):

        return False

    # Expert demonstration action
    def expert_action(self):

        return self.env.expert()

    # Check task success
    def success(self):

        return self.env.success()

    def stop(self):

        pass

    def recover(self):

        pass

    def close(self):

        pass
