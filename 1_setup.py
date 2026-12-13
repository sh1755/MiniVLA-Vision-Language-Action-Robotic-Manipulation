"""Step 1: choose the start (home) pose and what the camera sees.

The robot goes into hand-guiding (teaching) mode. Move it by hand to a pose where the
camera sees all three cubes anywhere on your workspace, then press keys in the window:

  h  save the current joint angles as the HOME pose
  c  select a crop rectangle (drag with the mouse, then ENTER) - mainly for a fixed camera
  r  reset crop to the centre square
  q  save config and quit

  python 1_setup.py        (python 1_setup.py --fake to try without hardware)
"""
import cv2, numpy as np
from common import load_config, save_config, make_hardware, to_model_image, put_text, is_fake

cfg = load_config()
robot, cam = make_hardware(cfg)
robot.teaching(True)
print(__doc__)
try:
    while True:
        frame = cam.read()
        small = to_model_image(frame, cfg)
        view = frame.copy()
        if cfg.get("crop"):
            x, y, w, h = cfg["crop"]; cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 255), 2)
        put_text(view, [f"camera mode: {cfg['camera_mode']}   home saved: {'yes' if cfg.get('home_q') else 'no'}",
                        "h = save home pose   c = crop   r = reset crop   q = quit"])
        big = cv2.resize(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), (240, 240), interpolation=cv2.INTER_NEAREST)
        view[-245:-5, -245:-5] = big
        cv2.putText(view, "network input", (view.shape[1] - 240, view.shape[0] - 250), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("1_setup", view)
        if is_fake():
            robot.tick()
        k = cv2.waitKey(30) & 0xFF
        if k == ord("h"):
            cfg["home_q"] = [float(v) for v in robot.joints()]
            pos = robot.position()
            print(f"home saved: end-effector at {np.round(pos, 3)}")
        elif k == ord("c"):
            r = cv2.selectROI("1_setup", frame, showCrosshair=False)
            if r[2] > 20 and r[3] > 20:
                cfg["crop"] = [int(v) for v in r]
        elif k == ord("r"):
            cfg["crop"] = None
        elif k == ord("q"):
            break
finally:
    robot.teaching(False)
    save_config(cfg)
    cam.close(); cv2.destroyAllWindows()
