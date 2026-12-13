"""Step 2: record demonstrations on the real Panda.

  python 2_record_demos.py                    # hand-guiding (recommended)
  python 2_record_demos.py --teleop keyboard  # move with the keyboard instead
  python 2_record_demos.py --fake --auto 30   # test without hardware (an expert drives)

For every demo:
  1. Arrange the 3 cubes in a NEW random layout (you can do this while the robot is at home).
  2. Press 1 / 2 / 3 in the window to choose red / green / blue (the program shows which
     colour has the fewest demos). The instruction appears on screen.
  3. Press SPACE to start recording.
  4. Hand-guiding: hold the robot (both hands on the arm, not in front of the camera)
     and move it smoothly above the cube, down, press G to close the gripper, lift ~10 cm.
     Keyboard: W/S = forward/back, A/D = left/right, R/F = up/down, G = gripper.
  5. Press ENTER to save, or X to throw the demo away. Q quits.
Each demo is saved to data/demo_XXXX.npz.
"""
import os, sys, glob, time
import numpy as np, cv2
from common import (load_config, make_hardware, to_model_image, put_text, Rate, DATA_DIR, is_fake)

cfg = load_config()
teleop = "keyboard" if "keyboard" in sys.argv else "hand"
auto = int(sys.argv[sys.argv.index("--auto") + 1]) if "--auto" in sys.argv else 0
if auto and not is_fake():
    sys.exit("--auto only works with --fake")
os.makedirs(DATA_DIR, exist_ok=True)
robot, cam = make_hardware(cfg)
rng = np.random.default_rng(int(time.time()))
KEYS = {ord("w"): (1, 0, 0), ord("s"): (-1, 0, 0), ord("a"): (0, 1, 0), ord("d"): (0, -1, 0), ord("r"): (0, 0, 1), ord("f"): (0, 0, -1)}
SAFE_LO, SAFE_HI = np.array([0.20, -0.45, 0.005]), np.array([0.80, 0.45, 0.65])   # broad limits while recording


def counts():
    c = {k: 0 for k in cfg["colours"]}
    for f in glob.glob(os.path.join(DATA_DIR, "demo_*.npz")):
        col = str(np.load(f)["colour"])
        c[col] = c.get(col, 0) + 1
    return c


def next_index():
    ids = [int(os.path.basename(f)[5:9]) for f in glob.glob(os.path.join(DATA_DIR, "demo_*.npz"))]
    return max(ids, default=-1) + 1


def save_demo(frames, instruction, colour):
    imgs = np.array([f[0] for f in frames]); states = np.array([f[1] for f in frames])
    if teleop == "hand":
        P = np.array([f[2] for f in frames]); G = np.array([f[3] for f in frames])
        act = np.concatenate([P[1:] - P[:-1], G[1:, None]], 1)            # label = what happened next
        imgs, states = imgs[:-1], states[:-1]
        moved = np.linalg.norm(act[:, :3], axis=1) > cfg["min_motion_m"]
        change = np.where(np.diff(np.concatenate([[G[0]], G[1:]])) != 0)[0]
        keep = moved.copy()
        for c in change:                                                     # keep frames around a grip change
            keep[max(0, c - 1):c + 3] = True
        imgs, states, act = imgs[keep], states[keep], act[keep]
    else:
        act = np.array([np.concatenate([f[2], [f[3]]]) for f in frames])
    if len(act) < 5:
        print("demo too short - not saved"); return False
    path = os.path.join(DATA_DIR, f"demo_{next_index():04d}.npz")
    np.savez_compressed(path, images=imgs.astype(np.uint8), states=states.astype(np.float32),
                        actions=act.astype(np.float32), instruction=instruction, colour=colour, teleop=teleop)
    print(f"saved {path}: {len(act)} samples, '{instruction}'")
    return True


print(__doc__)
saved = 0
quit_all = False
while not quit_all and (not auto or saved < auto):
    robot.home()
    # ------------------------------------------------ choose colour
    c = counts()
    colour = min(c, key=c.get)
    while not auto:
        frame = cam.read()
        put_text(frame, [f"Demos: " + "  ".join(f"{k}={v}" for k, v in c.items()),
                         f"Target: {colour.upper()}   (1 red, 2 green, 3 blue)",
                         "New cube layout? Then SPACE = start, Q = quit"])
        cv2.imshow("2_record_demos", frame)
        if is_fake():
            robot.tick()
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("1"), ord("2"), ord("3")):
            colour = cfg["colours"][k - ord("1")]
        elif k == ord(" "):
            break
        elif k == ord("q"):
            quit_all = True; break
    if quit_all:
        break
    instruction = rng.choice(cfg["templates"]).format(c=colour)
    if is_fake():
        robot.set_task(colour)
    # ------------------------------------------------ record
    if teleop == "hand":
        robot.teaching(True)
        target = robot.position()
        if auto:
            target = robot.start_cartesian()
    else:
        target = robot.start_cartesian()
    grip = 0.0
    frames, t0, decision = [], time.time(), None
    rate = Rate(cfg["rate_hz"])
    while decision is None:
        frame = cam.read()
        img = to_model_image(frame, cfg)
        st = robot.state()
        k = -1
        if not auto:
            view = frame.copy()
            cv2.circle(view, (view.shape[1] - 25, 25), 10, (0, 0, 255), -1)
            put_text(view, [f'"{instruction}"', f"REC {len(frames)} frames  gripper {'CLOSED' if grip else 'open'}",
                            "G gripper   ENTER save   X discard" + ("   WASD RF move" if teleop == "keyboard" else "")])
            cv2.imshow("2_record_demos", view)
            k = cv2.waitKey(1) & 0xFF
        if auto:                                            # expert drives the fake robot
            a = robot.expert_action()
            target = np.clip(target + np.clip(a[:3], -cfg["max_step_m"], cfg["max_step_m"]), SAFE_LO, SAFE_HI)
            robot.set_target(target)
            if a[3] > 0.5 and not grip:
                k = ord("g")
            if robot.success() and robot.position()[2] > 0.20:
                k = 13
            if len(frames) > 120:
                k = ord("x")
        if k == ord("g"):
            grip = 1.0 - grip
            robot.close_gripper() if grip else robot.open_gripper()
        if teleop == "hand":
            frames.append((img, st, st[:3].copy(), grip))
        else:
            d = np.array(KEYS.get(k, (0, 0, 0)), float) * cfg["keyboard_step_m"]
            if d.any() or k == ord("g"):
                frames.append((img, st, d, grip))
                target = np.clip(target + d, SAFE_LO, SAFE_HI)
                robot.set_target(target)
        if k in (13, 10):
            decision = "save"
        elif k == ord("x"):
            decision = "discard"
        elif k == ord("q"):
            decision, quit_all = "discard", True
        elif time.time() - t0 > cfg["max_episode_s"] * (3 if teleop == "keyboard" else 1) and not auto:
            print("time limit reached - press ENTER to save or X to discard")
        robot.tick()
        if not is_fake():
            rate.sleep()
    # ------------------------------------------------ finish
    if teleop == "hand":
        robot.teaching(False)
    robot.stop()
    if decision == "save" and save_demo(frames, instruction, colour):
        saved += 1
    else:
        print("discarded")
    robot.open_gripper(wait=True)

print(f"recorded {saved} demos this session; total per colour: {counts()}")
cam.close(); robot.close(); cv2.destroyAllWindows()
