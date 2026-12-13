"""Shared code: configuration, RealSense camera, Franka Panda robot and safety helpers.

Everything that touches hardware lives here, so the numbered scripts stay short.
Use --fake on any script to run with a PyBullet stand-in (no robot, no camera).
"""
import json, os, sys, time, threading
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
DATA_DIR = os.path.join(HERE, "data")

DEFAULTS = {
    "robot_ip": "172.16.0.2",
    "camera_mode": "wrist",            # "wrist" (on the hand, recommended) or "scene" (fixed)
    "camera_width": 640, "camera_height": 480, "camera_fps": 30,
    "crop": None,                      # [x, y, w, h] in camera pixels, None = centre square
    "image_size": 64,                  # network input size
    "rate_hz": 10,                     # control / recording rate
    "max_step_m": 0.015,               # largest move per step (1.5 cm at 10 Hz = 15 cm/s)
    "keyboard_step_m": 0.01,           # step per key press when using keyboard teleop
    "min_motion_m": 0.002,             # kinesthetic frames that move less than this are dropped
    "home_q": None,                    # joint angles of the start pose (set with 1_setup.py)
    "workspace": None,                 # [[xmin,ymin,zmin],[xmax,ymax,zmax]] learned from demos
    "workspace_margin_m": 0.02,
    "cube_width_m": 0.045,
    "grasp_force_n": 20.0,
    "translational_stiffness": 500.0,  # N/m  (lower = softer, safer)
    "rotational_stiffness": 30.0,      # Nm/rad
    "target_filter": 0.01,             # smooths 10 Hz targets inside the 1 kHz controller
    "max_episode_s": 40,
    "colours": ["red", "green", "blue"],
    "templates": ["pick up the {c} cube", "grab the {c} block", "lift the {c} cube",
                  "please pick the {c} one", "get the {c} cube"],
}


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        cfg.update(json.load(open(CONFIG_PATH)))
    return cfg


def save_config(cfg):
    json.dump(cfg, open(CONFIG_PATH, "w"), indent=2)
    print(f"saved {CONFIG_PATH}")


def is_fake():
    return "--fake" in sys.argv


# ----------------------------------------------------------------------------- images
def to_model_image(bgr, cfg):
    """Camera frame (BGR, any size) -> RGB uint8 image_size x image_size."""
    h, w = bgr.shape[:2]
    if cfg.get("crop"):
        x, y, cw, ch = [int(v) for v in cfg["crop"]]
        bgr = bgr[y:y + ch, x:x + cw]
    else:                                         # centre square
        s = min(h, w)
        bgr = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    s = cfg["image_size"]
    small = cv2.resize(bgr, (s, s), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


class RealSenseCamera:
    def __init__(self, cfg):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        c = rs.config()
        c.enable_stream(rs.stream.color, cfg["camera_width"], cfg["camera_height"], rs.format.bgr8, cfg["camera_fps"])
        self.pipe.start(c)
        for _ in range(30):                       # let auto-exposure settle
            self.pipe.wait_for_frames()

    def read(self):
        f = self.pipe.wait_for_frames(2000).get_color_frame()
        return np.asanyarray(f.get_data()).copy()

    def close(self):
        self.pipe.stop()


class WebcamCamera:                               # for testing at home without a RealSense
    def __init__(self, cfg, index=0):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera_width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera_height"])

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("webcam read failed")
        return f

    def close(self):
        self.cap.release()


# ----------------------------------------------------------------------------- robot
class PandaRobot:
    """Thin wrapper around panda-py: home pose, hand-guiding, Cartesian impedance, gripper."""

    def __init__(self, cfg):
        import panda_py
        from panda_py import libfranka, controllers
        self.cfg, self._controllers = cfg, controllers
        print(f"connecting to Panda at {cfg['robot_ip']} ...")
        self.panda = panda_py.Panda(cfg["robot_ip"])
        self.gripper = libfranka.Gripper(cfg["robot_ip"])
        self.ctrl, self.ori = None, None
        self.grip_closed = False
        self._grip_thread = None
        self._width = 0.08

    # --- state
    def position(self):
        return np.asarray(self.panda.get_position()).flatten()

    def gripper_width(self):
        if self.gripper_busy():                      # don't talk to the gripper while it is moving
            return self._width
        try:
            self._width = float(self.gripper.read_once().width)
        except Exception:
            pass
        return self._width

    def state(self):
        return np.concatenate([self.position(), [self.gripper_width() / 0.08]]).astype(np.float32)

    def joints(self):
        return np.asarray(self.panda.q).flatten().tolist()

    # --- motion
    def home(self):
        self.stop()
        if self.cfg.get("home_q"):
            self.panda.move_to_joint_position(np.array(self.cfg["home_q"]), speed_factor=0.15)
        else:
            self.panda.move_to_start(speed_factor=0.15)
        self.open_gripper(wait=True)

    def teaching(self, on):
        self.panda.teaching_mode(bool(on))

    def start_cartesian(self):
        k, kr = self.cfg["translational_stiffness"], self.cfg["rotational_stiffness"]
        imp = np.diag([k, k, k, kr, kr, kr]).astype(float)
        self.ctrl = self._controllers.CartesianImpedance(impedance=imp, filter_coeff=self.cfg["target_filter"])
        self.ori = np.asarray(self.panda.get_orientation()).flatten()
        self.panda.start_controller(self.ctrl)
        return self.position()

    def set_target(self, pos):
        self.ctrl.set_control(np.asarray(pos, float), self.ori)

    def stop(self):
        if self.ctrl is not None:
            try:
                self.panda.stop_controller()
            except Exception:
                pass
            self.ctrl = None

    def recover(self):
        self.panda.recover()

    def tick(self):                      # real robot: the 1 kHz controller runs by itself
        pass

    # --- gripper (blocking calls run in a thread so recording continues)
    def _grip(self, close):
        try:
            if close:
                w = self.cfg["cube_width_m"]
                self.gripper.grasp(w, 0.1, self.cfg["grasp_force_n"], 0.03, 0.03)
            else:
                self.gripper.move(0.08, 0.1)
        except Exception as e:
            print("gripper:", e)

    def close_gripper(self, wait=False):
        self.grip_closed = True
        self._run_grip(True, wait)

    def open_gripper(self, wait=False):
        self.grip_closed = False
        self._run_grip(False, wait)

    def _run_grip(self, close, wait):
        if self._grip_thread is not None and self._grip_thread.is_alive():
            self._grip_thread.join()
        self._grip_thread = threading.Thread(target=self._grip, args=(close,), daemon=True)
        self._grip_thread.start()
        if wait:
            self._grip_thread.join()

    def gripper_busy(self):
        return self._grip_thread is not None and self._grip_thread.is_alive()

    def close(self):
        self.stop()


def make_hardware(cfg):
    """Returns (robot, camera). With --fake both come from the PyBullet stand-in."""
    if is_fake():
        from fake_hw import FakeWorld
        w = FakeWorld(cfg)
        return w.robot, w.camera
    cam = WebcamCamera(cfg) if "--webcam" in sys.argv else RealSenseCamera(cfg)
    return PandaRobot(cfg), cam


class Rate:
    def __init__(self, hz):
        self.dt, self.t = 1.0 / hz, time.time()

    def sleep(self):
        self.t += self.dt
        d = self.t - time.time()
        if d > 0:
            time.sleep(d)
        else:
            self.t = time.time()


def put_text(img, lines, y0=22, color=(255, 255, 255)):
    for k, t in enumerate(lines):
        y = y0 + 22 * k
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def show(name, img):
    if "--headless" in sys.argv:
        return -1
    cv2.imshow(name, img)
    return cv2.waitKey(1) & 0xFF
