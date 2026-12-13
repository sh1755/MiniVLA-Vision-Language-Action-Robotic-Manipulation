
"""
MiniVLA Policy Execution
Franka Panda + RealSense / PyBullet simulation

Simulation:
    python 4_run_policy.py --fake
    python 4_run_policy.py --fake --auto 30

Language instruction:
    python 4_run_policy.py --fake --instruction "grab the blue block"

Automatic language testing:
    python 4_run_policy.py --fake --auto 10 --instruction "grab the green block"

Keyboard:
    1 = Red
    2 = Green
    3 = Blue
    SPACE = Start
    S = Success
    F = Failure
    ESC = Stop
    Q = Quit
"""

import sys
import time
import csv
import os

import numpy as np
import torch
import cv2

from common import (
    load_config,
    make_hardware,
    to_model_image,
    put_text,
    Rate,
    is_fake
)

from model import load_policy


# ==========================================
# CONFIGURATION
# ==========================================

arg = lambda n, d: (
    type(d)(sys.argv[sys.argv.index(n) + 1])
    if n in sys.argv else d
)

cfg = load_config()

policy_path = arg("--policy", "policy.pt")
speed = arg("--speed", 1.0)

fixed_text = arg("--instruction", "")
auto = arg("--auto", 0)

dry = "--dry-run" in sys.argv

# Require separate hardware validation before real execution
if not is_fake():
    sys.exit(
        "This revised runner is for simulation testing only. "
        "Use --fake."
    )

if not cfg.get("workspace"):
    sys.exit(
        "No workspace box in config.json. "
        "Run 3_train.py first."
    )

LO = np.array(cfg["workspace"][0])
HI = np.array(cfg["workspace"][1])


# ==========================================
# LANGUAGE TARGET EXTRACTION
# ==========================================

def get_target_colour(text, default_colour):

    text = text.lower()

    matches = [
        c for c in cfg["colours"]
        if c.lower() in text
    ]

    if len(matches) == 1:
        return matches[0]

    if text == "":
        return default_colour

    raise ValueError(
        "Instruction must contain exactly one "
        "supported colour."
    )


if fixed_text:
    get_target_colour(fixed_text, cfg["colours"][0])


# ==========================================
# LOAD TRAINED VLA
# ==========================================

model, tok, ck = load_policy(policy_path)

model.eval()

step = ck["max_step_m"] * min(
    max(speed, 0.1), 1.0
)

robot, cam = make_hardware(cfg)

rng = np.random.default_rng()


# ==========================================
# CAMERA WINDOW
# ==========================================

WINDOW = "MiniVLA - Wrist Camera"

cv2.namedWindow(
    WINDOW,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW,
    800,
    600
)


# ==========================================
# RESULT LOGGING
# ==========================================

log_path = "run_results.csv"

new_log = not os.path.exists(log_path)

log = open(log_path, "a", newline="")

W = csv.writer(log)

if new_log:
    W.writerow([
        "time",
        "policy",
        "instruction",
        "result",
        "steps",
        "speed",
        "dry_run"
    ])

results = []

colour_results = {
    c: {"success": 0, "total": 0}
    for c in cfg["colours"]
}


# ==========================================
# MODEL PREDICTION
# ==========================================

def predict(frame, text, st):

    img = to_model_image(frame, cfg)

    x = (
        torch.from_numpy(img)
        .permute(2, 0, 1)[None]
        .float() / 255
    )

    with torch.no_grad():

        d, g = model(
            x,
            torch.tensor([tok(text)]),
            torch.from_numpy(st)[None]
        )

    return (
        d[0].numpy(),
        float(torch.sigmoid(g[0]))
    )


# ==========================================
# DISPLAY
# ==========================================

print(__doc__)

print("=" * 50)
print("MiniVLA loaded successfully")
print("Model:", policy_path)
print("Simulation:", is_fake())
print("Speed:", speed)
print("=" * 50)


# ==========================================
# MAIN EPISODE LOOP
# ==========================================

episode = 0
quit_all = False

try:

    while not quit_all and (
        not auto or episode < auto
    ):

        colour = cfg["colours"][
            episode % len(cfg["colours"])
        ]

        if fixed_text:
            colour = get_target_colour(
                fixed_text, colour
            )

        # Set target before resetting simulation
        robot.set_task(colour)
        robot.home()

        # ----------------------------------
        # WAIT FOR MANUAL START
        # ----------------------------------

        while not auto:

            frame = cam.read()

            text = fixed_text or (
                f"pick up the {colour} cube"
            )

            put_text(
                frame,
                [
                    f'Instruction: "{text}"',
                    "1/2/3 colour   SPACE start",
                    "Q quit",
                    "MiniVLA Simulation"
                ],
                color=(0, 200, 255)
            )

            cv2.imshow(WINDOW, frame)

            robot.tick()

            k = cv2.waitKey(30) & 0xFF

            if k in (
                ord("1"),
                ord("2"),
                ord("3")
            ) and not fixed_text:

                colour = cfg["colours"][
                    k - ord("1")
                ]

            elif k == ord(" "):
                break

            elif k in (ord("q"), 27):

                quit_all = True
                break

        if quit_all:
            break

        # ----------------------------------
        # SELECT LANGUAGE INSTRUCTION
        # ----------------------------------

        if fixed_text:

            text = fixed_text

        elif auto:

            text = rng.choice(
                cfg["templates"]
            ).format(c=colour)

        else:

            text = f"pick up the {colour} cube"

        # FIX: align instruction and actual target
        colour = get_target_colour(text, colour)

        robot.set_task(colour)

        print(
            f"\nEpisode {episode + 1}"
        )

        print("Instruction:", text)
        print("Target colour:", colour)

        # ----------------------------------
        # INITIALIZE CONTROL
        # ----------------------------------

        if dry:

            robot.teaching(True)
            target = robot.position()

        else:

            target = robot.start_cartesian()

        close_votes = 0
        open_votes = 0
        n = 0

        virt_closed = False
        result = None

        t0 = time.time()

        rate = Rate(cfg["rate_hz"])

        # ----------------------------------
        # CLOSED-LOOP VLA CONTROL
        # ----------------------------------

        try:

            while result is None:

                frame = cam.read()

                st = robot.state()

                d, p_close = predict(
                    frame,
                    text,
                    st
                )

                pos = st[:3]

                move = np.clip(
                    d * step,
                    -step,
                    step
                )

                # Original workspace control
                base = (
                    target
                    if np.linalg.norm(
                        target - pos
                    ) < 0.03
                    else pos
                )

                target = np.clip(
                    base + move,
                    LO,
                    HI
                )

                if (
                    not dry
                    and not robot.gripper_busy()
                ):

                    robot.set_target(target)

                # --------------------------
                # GRIPPER CONTROL
                # --------------------------

                close_votes = (
                    close_votes + 1
                    if p_close > 0.6
                    else 0
                )

                open_votes = (
                    open_votes + 1
                    if p_close < 0.2
                    else 0
                )

                if dry:

                    virt_closed = (
                        virt_closed
                        or close_votes >= 2
                    ) and not open_votes >= 3

                elif (
                    not robot.grip_closed
                    and close_votes >= 2
                ):

                    robot.close_gripper(
                        wait=False
                    )

                elif (
                    robot.grip_closed
                    and open_votes >= 3
                ):

                    robot.open_gripper()

                elif (
                    robot.grip_closed
                    and not robot.gripper_busy()
                    and robot.gripper_width() < 0.008
                ):

                    print(
                        "Missed cube: opening "
                        "gripper and moving up."
                    )

                    robot.open_gripper(
                        wait=False
                    )

                    target = np.clip(
                        pos + np.array(
                            [0, 0, 0.05]
                        ),
                        LO,
                        HI
                    )

                n += 1

                # --------------------------
                # LIVE CAMERA DISPLAY
                # --------------------------

                view = frame.copy()

                grip_status = (
                    virt_closed
                    if dry
                    else robot.grip_closed
                )

                put_text(
                    view,
                    [
                        f"Episode: {episode + 1}",
                        f"Target: {colour.upper()}",
                        f"Step: {n}",
                        f"X: {move[0]*100:+.1f} cm",
                        f"Y: {move[1]*100:+.1f} cm",
                        f"Z: {move[2]*100:+.1f} cm",
                        f"P(close): {p_close:.2f}",
                        f"Gripper: "
                        f"{'CLOSED' if grip_status else 'OPEN'}"
                    ]
                )

                cv2.rectangle(
                    view,
                    (10, view.shape[0] - 25),
                    (
                        10 + int(200 * p_close),
                        view.shape[0] - 10
                    ),
                    (0, 255, 0),
                    -1
                )

                cv2.imshow(WINDOW, view)

                k = cv2.waitKey(1) & 0xFF

                # --------------------------
                # CHECK EPISODE RESULT
                # --------------------------

                if k == ord("s") and not auto:

                    result = "success"

                elif k == ord("f"):

                    result = "fail"

                elif k in (27, ord("q")):

                    result = "stopped"
                    quit_all = True

                elif (
                    not dry
                    and robot.success()
                    and robot.position()[2] > 0.2
                ):

                    result = "success"

                elif n > 100:

                    result = "fail"

                if result is None:

                    robot.tick()

        except Exception as e:

            print("Simulation error:", e)

            result = "error"
            quit_all = True

        finally:

            if dry:
                robot.teaching(False)

            robot.stop()

        # ----------------------------------
        # SAVE EPISODE RESULTS
        # ----------------------------------

        episode += 1

        results.append(result)

        if result in ("success", "fail"):

            colour_results[colour]["total"] += 1

            if result == "success":

                colour_results[colour][
                    "success"
                ] += 1

        print(
            f"Episode {episode}: "
            f"{text!r} -> {result} "
            f"after {n} steps"
        )

        W.writerow([
            time.strftime("%H:%M:%S"),
            policy_path,
            text,
            result,
            n,
            speed,
            dry
        ])

        log.flush()

except KeyboardInterrupt:

    print("\nSimulation stopped by user.")

finally:

    robot.stop()

    log.close()
    cam.close()
    robot.close()

    cv2.destroyAllWindows()


# ==========================================
# FINAL PERFORMANCE REPORT
# ==========================================

successes = results.count("success")
failures = results.count("fail")

total = successes + failures

success_rate = (
    100 * successes / total
    if total > 0 else 0
)

print("\n" + "=" * 50)

print("MINIVLA PERFORMANCE REPORT")

print("=" * 50)

print("Completed tests :", total)
print("Successful      :", successes)
print("Failed          :", failures)
print("Other outcomes  :", len(results) - total)
print(f"Success rate    : {success_rate:.2f}%")

print("-" * 50)

for colour, stats in colour_results.items():

    s = stats["success"]
    t = stats["total"]

    percentage = (
        100 * s / t
        if t > 0 else 0
    )

    print(
        f"{colour.upper():10s}: "
        f"{s}/{t} "
        f"({percentage:.1f}%)"
    )

print("=" * 50)

print("Results saved to:", log_path)
