# MiniVLA on a real Franka Panda (Intel RealSense D435i)

Teach a real Panda to follow "pick up the red / green / blue cube" from your own
demonstrations. Same idea as the simulation project (MiniVLA_Franka), now with
real hardware. The full step-by-step guide is in `MiniVLA_Real_Panda_Guide.pdf`.

## Hardware
- Franka Emika Panda (FER) with Franka Hand, FCI activated
- Intel RealSense D435i on a USB 3 port (colour stream only), rigidly mounted on the Franka Hand (wrist camera).
  In our simulated test a fixed camera above the table reached only 4/30 even with 120 demos.
- Linux PC (Ubuntu 22.04 recommended) connected to the robot by Ethernet
- Three 4-5 cm cubes: red, green, blue

## Install
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
`panda-python` from pip ships libfranka 0.9.2 (Panda system version >= 4.2.1).
Older Panda system versions need another wheel - see the guide, section 2.

## The process
| Step | Command | What happens |
|---|---|---|
| 0 | `python 0_check_setup.py` | checks packages, camera and robot connection |
| 1 | `python 1_setup.py` | hand-guide to a home pose where the camera sees the workspace, press `h` |
| 2 | `python 2_record_demos.py` | record demos by hand-guiding (aim for 40 per colour) |
| - | `python 5_view_data.py` | check / play / delete demos |
| 3 | `python 3_train.py` | train (about 1-3 minutes on a CPU) -> `policy.pt` |
| 4a | `python 4_run_policy.py --dry-run` | you move the robot, the model only predicts |
| 4b | `python 4_run_policy.py --speed 0.5` | robot moves by itself, half speed |
| 4c | `python 4_run_policy.py` | full speed; press S / F to log success or failure |

Add `--fake` to any command to test with a PyBullet stand-in (no robot, no camera).
Add `--webcam` to use a normal webcam instead of the RealSense.

## Safety
- One person always holds the external enable / stop button.
- The policy never leaves the box spanned by your demos (+2 cm), never moves more than
  1.5 cm per step, the target never runs more than 3 cm ahead of the gripper, and the
  arm uses soft Cartesian impedance control (500 N/m).
- Start with `--dry-run`, then `--speed 0.5`.

## What we tested before giving you this
Everything except the real robot and camera calls was run end-to-end with `--fake`:
recording, training, and closed-loop running (wrist camera, 120 demos: 30/30;
60 demos: 12/15, failures were picking the wrong colour - record enough demos per colour;
fixed scene camera, 120 demos: 4/30).
The panda-py and pyrealsense2 calls follow their official APIs but have not been run
on your robot - do step 0 and the dry run first.
