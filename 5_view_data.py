"""Step 5 (any time): check your recorded demos.

  python 5_view_data.py            # summary + data_overview.jpg (first frame of every demo)
  python 5_view_data.py --play 3   # play demo 3 in a window (what the network sees)
  python 5_view_data.py --delete 3 # delete a bad demo
"""
import sys, glob, os
import numpy as np, cv2
from common import DATA_DIR

files = sorted(glob.glob(os.path.join(DATA_DIR, "demo_*.npz")))
if "--delete" in sys.argv:
    i = int(sys.argv[sys.argv.index("--delete") + 1])
    f = os.path.join(DATA_DIR, f"demo_{i:04d}.npz"); os.remove(f); print("deleted", f); sys.exit()
if "--play" in sys.argv:
    i = int(sys.argv[sys.argv.index("--play") + 1])
    d = np.load(os.path.join(DATA_DIR, f"demo_{i:04d}.npz"))
    for img, a in zip(d["images"], d["actions"]):
        v = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (384, 384), interpolation=cv2.INTER_NEAREST)
        cv2.putText(v, f"{d['instruction']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(v, f"dx {a[0]*100:+.1f} dy {a[1]*100:+.1f} dz {a[2]*100:+.1f} cm  grip {int(a[3])}", (8, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("demo", v)
        if cv2.waitKey(100) & 0xFF == ord("q"):
            break
    sys.exit()
counts, n, tiles = {}, 0, []
for f in files:
    d = np.load(f); c = str(d["colour"]); counts[c] = counts.get(c, 0) + 1; n += len(d["actions"])
    t = cv2.resize(cv2.cvtColor(d["images"][0], cv2.COLOR_RGB2BGR), (128, 128), interpolation=cv2.INTER_NEAREST)
    cv2.putText(t, os.path.basename(f)[5:9] + " " + c, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    tiles.append(t)
print(f"{len(files)} demos, {n} samples, per colour: {counts}")
if tiles:
    cols = 10; rows = (len(tiles) + cols - 1) // cols
    grid = np.zeros((rows * 128, cols * 128, 3), np.uint8)
    for k, t in enumerate(tiles):
        grid[(k // cols) * 128:(k // cols + 1) * 128, (k % cols) * 128:(k % cols + 1) * 128] = t
    cv2.imwrite("data_overview.jpg", grid); print("wrote data_overview.jpg")
