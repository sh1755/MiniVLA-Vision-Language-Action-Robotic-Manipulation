"""Step 0: check Python packages, the RealSense D435i and the connection to the Panda.

  python 0_check_setup.py                # everything
  python 0_check_setup.py --camera-only  # just the camera
  python 0_check_setup.py --fake         # test without hardware
Saves check_camera.jpg so you can see what the camera sees.
"""
import sys, importlib
import numpy as np
import cv2
from common import load_config, save_config, CONFIG_PATH, is_fake, to_model_image
import os

cfg = load_config()
if not os.path.exists(CONFIG_PATH):
    save_config(cfg)
ok = True
print("1) Python packages")
for mod in ["numpy", "torch", "cv2"] + ([] if is_fake() else ["pyrealsense2"] + ([] if "--camera-only" in sys.argv else ["panda_py"])):
    try:
        m = importlib.import_module(mod)
        print(f"   OK  {mod} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"   MISSING {mod}: {e}")

print("2) Camera")
try:
    if is_fake():
        from fake_hw import FakeWorld
        world = FakeWorld(cfg); cam, robot = world.camera, world.robot
    else:
        from common import RealSenseCamera
        cam = RealSenseCamera(cfg); robot = None
    frame = cam.read()
    small = to_model_image(frame, cfg)
    cv2.imwrite("check_camera.jpg", frame)
    cv2.imwrite("check_camera_model_input.png", cv2.resize(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), (256, 256), interpolation=cv2.INTER_NEAREST))
    print(f"   OK  frame {frame.shape[1]}x{frame.shape[0]}, brightness {frame.mean():.0f}/255 -> check_camera.jpg, check_camera_model_input.png")
except Exception as e:
    ok = False
    print("   CAMERA FAILED:", e)
    print("   Try: realsense-viewer, a USB 3 port (blue), and unplug/replug the camera.")

if "--camera-only" not in sys.argv:
    print(f"3) Robot at {cfg['robot_ip']}")
    try:
        if not is_fake():
            from common import PandaRobot
            robot = PandaRobot(cfg)
        pos = robot.position()
        print(f"   OK  end-effector at x={pos[0]:.3f} y={pos[1]:.3f} z={pos[2]:.3f} m")
        print(f"   OK  gripper width {robot.gripper_width() * 100:.1f} cm")
        if not is_fake() and input("   Home the gripper now (fingers will move)? [y/N] ").lower() == "y":
            robot.gripper.homing()
            print("   OK  gripper homed")
    except Exception as e:
        ok = False
        print("   ROBOT FAILED:", e)
        print("   Check: Desk -> brakes unlocked, FCI activated, blue lights; ping", cfg["robot_ip"])
print("\nALL GOOD" if ok else "\nFix the problems above before continuing.")
