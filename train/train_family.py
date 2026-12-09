"""
Entrena una familia AndesUNet sobre TODA la data de train (igual que el notebook) y la guarda en models/<name>/.

    python train/train_family.py --name m_gfs_xl2 --enc_w 128 --base 128 --seeds 0 1 2 3 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from andescope.core import Norm, save_members, windows  # noqa: E402
from andescope.training import train_one  # noqa: E402

STD = {"lags": [-2, -1, 0, 1, 2], "enc_w": 64, "base": 48, "emb": 8, "use_doy": False, "epochs": 20, "bs": 32,
       "lr": 0.002, "wd": 0.0001, "loss": "mse", "var_w": [1, 1, 1, 1], "noise": 0.0, "target": "gfs"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--enc_w", type=int, required=True)
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    cfg = dict(STD, enc_w=a.enc_w, base=a.base)

    d = ROOT / "data"
    tr, st = np.load(d / "train.npz"), dict(np.load(d / "static.npz"))
    X, Y, t = tr["X"], tr["Y"], tr["times"].astype(str)
    norm = Norm.fit(X, Y, t, mode=cfg["target"], st=st)
    W = windows(X, t, cfg["lags"])
    t0, states = time.time(), []
    for s in a.seeds:
        _, sd, _, _ = train_one(cfg, st, W, Y, t, norm, seed=s, device="cuda", log=lambda *_: None)
        states.append({k: v.cpu() for k, v in sd.items()})
        print(f"{a.name} · semilla {s} · {time.time() - t0:.0f}s", flush=True)
    MD = ROOT / "models" / a.name
    MD.mkdir(parents=True, exist_ok=True)
    save_members(states, MD)
    norm.save(MD / "andescope_norm.npz")
    (MD / "andescope_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("GUARDADO", MD, flush=True)


if __name__ == "__main__":
    main()
