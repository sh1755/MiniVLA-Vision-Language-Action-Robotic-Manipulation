"""Step 3: train MiniVLA on everything in data/ (imitation learning / behaviour cloning).

  python 3_train.py                  # 30 epochs -> policy.pt
  python 3_train.py --epochs 50 --out policy_v2.pt
  python 3_train.py --no-language    # ablation
Also stores the workspace box (from your demos) in config.json; 4_run_policy.py
will never move the robot outside it.
"""
import sys, glob, os, time, json
import numpy as np, torch, torch.nn.functional as F
from model import MiniVLA, Tokenizer
from common import load_config, save_config, DATA_DIR

arg = lambda n, d: type(d)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d
epochs, out = arg("--epochs", 30), arg("--out", "policy.pt")
use_lang = "--no-language" not in sys.argv
cfg = load_config()
torch.manual_seed(0); np.random.seed(0)

files = sorted(glob.glob(os.path.join(DATA_DIR, "demo_*.npz")))
if len(files) < 6:
    sys.exit(f"only {len(files)} demos in {DATA_DIR} - record more first")
I, S, A, L, E = [], [], [], [], []
for k, f in enumerate(files):
    d = np.load(f)
    n = len(d["actions"])
    I.append(d["images"]); S.append(d["states"]); A.append(d["actions"])
    L += [str(d["instruction"])] * n; E += [k] * n
I, S, A, E = np.concatenate(I), np.concatenate(S), np.concatenate(A), np.array(E)
print(f"{len(files)} demos, {len(A)} samples, image {I.shape[1]}x{I.shape[2]}")

# workspace box for the safety layer
lo, hi = S[:, :3].min(0) - cfg["workspace_margin_m"], S[:, :3].max(0) + cfg["workspace_margin_m"]
lo[2] = max(lo[2], S[:, 2].min() - 0.005)           # never go more than 5 mm below the lowest demo
cfg["workspace"] = [lo.round(4).tolist(), hi.round(4).tolist()]
save_config(cfg)
print("workspace box:", cfg["workspace"])

tok = Tokenizer([t.format(c=c) for t in cfg["templates"] for c in cfg["colours"]] + L)
T = torch.tensor([tok(s) for s in L])
X = torch.from_numpy(I).permute(0, 3, 1, 2).contiguous()
St = torch.from_numpy(S)
D = torch.from_numpy(np.clip(A[:, :3] / cfg["max_step_m"], -1, 1)).float()
G = torch.from_numpy(A[:, 3]).float()

ep_ids = np.unique(E); rng = np.random.default_rng(0); rng.shuffle(ep_ids)
val_eps = set(ep_ids[:max(1, len(ep_ids) // 8)])
val = np.array([e in val_eps for e in E]); tr, va = np.where(~val)[0], np.where(val)[0]
print(f"train {len(tr)} samples / validation {len(va)} samples ({len(val_eps)} demos)")

model = MiniVLA(len(tok.vocab), cfg["image_size"], use_lang)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
pos_w = torch.tensor(max(1.0, float((G == 0).sum() / max(1, (G == 1).sum())) ** 0.5))


def batch(idx, aug):
    x = X[idx].float() / 255
    if aug:                                            # real-world augmentation
        B = len(idx)
        x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1)) + 0.08 * (torch.rand(B, 3, 1, 1) - 0.5)   # brightness / colour cast
        dx, dy = np.random.randint(-3, 4, 2)
        x = torch.roll(x, (int(dy), int(dx)), (2, 3)).clamp(0, 1)
    s = St[idx] + (torch.randn(len(idx), 4) * torch.tensor([0.003, 0.003, 0.003, 0.0]) if aug else 0)
    return x, T[idx], s, D[idx], G[idx]


def run(idx, aug=False):
    x, t, s, d, g = batch(idx, aug)
    pd, pg = model(x, t, s)
    ld = F.mse_loss(pd, d); lg = F.binary_cross_entropy_with_logits(pg, g, pos_weight=pos_w)
    return ld + 0.5 * lg, ld, ((pg > 0) == (g > 0.5)).float().mean(), (x, t, s, pd)


hist, t0 = [], time.time()
for e in range(epochs):
    model.train(); np.random.shuffle(tr); tl = []
    for i in range(0, len(tr), 64):
        loss, *_ = run(tr[i:i + 64], aug=True)
        opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    sched.step(); model.eval()
    with torch.no_grad():
        vl, _, acc, (x, t, s, pd) = run(va[:1024])
        perm = torch.randperm(len(x)); pd2, _ = model(x[perm], t, s)
        img_dep = float((pd - pd2).abs().mean())
    hist.append(dict(epoch=e + 1, train=float(np.mean(tl)), val=float(vl), grip_acc=float(acc), img_dep=img_dep))
    print(f"epoch {e+1:3d}  train {np.mean(tl):.4f}  val {float(vl):.4f}  grip-acc {float(acc):.3f}  img-dep {img_dep:.3f}  {time.time()-t0:.0f}s", flush=True)

torch.save({"model": model.state_dict(), "vocab": tok.vocab, "image_size": cfg["image_size"], "use_language": use_lang,
            "max_step_m": cfg["max_step_m"], "n_demos": len(files)}, out)
json.dump(hist, open(out.replace(".pt", "_history.json"), "w"), indent=1)
print(f"saved {out}")
if hist[-1]["img_dep"] < 0.05:
    print("WARNING: img-dep is very low - the model may be ignoring the camera. Record more varied demos.")
