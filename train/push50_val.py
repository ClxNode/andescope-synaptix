"""
Validación estacional (entrena < 1 jun 2024, valida junio completo) de familias candidatas
para la submission final. Guarda predicciones de validación por familia para probar ensambles.

    python train/push50_val.py --fam gfs gfs_big gfs_xl
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from andescope.core import Norm, climatology, hour_of, predict_members, score, temporal_smooth, windows  # noqa: E402
from andescope.training import train_one  # noqa: E402

BASE = dict(lags=[-2, -1, 0, 1, 2], emb=8, use_doy=False, epochs=20, bs=32, lr=2e-3, wd=1e-4,
            loss="mse", var_w=[1, 1, 1, 1], noise=0.0, target="gfs")
FAMS = {
    "gfs": dict(enc_w=64, base=48),
    "gfs_big": dict(enc_w=96, base=64),
    "gfs_xl": dict(enc_w=128, base=96),
    "gfs_xl2": dict(enc_w=128, base=128),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", nargs="+", default=list(FAMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "reports" / "val_seasonal"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = ROOT / "data"
    tr, st = np.load(d / "train.npz"), dict(np.load(d / "static.npz"))
    X, Y, t = tr["X"], tr["Y"], tr["times"].astype(str)
    trn, val = t < "2024060100", t >= "2024060100"
    clim_rmse = np.sqrt(((climatology(Y[trn], t[trn])[hour_of(t[val])] - Y[val]) ** 2).mean(axis=(0, 1, 2)))
    np.save(out / "Yval.npy", Y[val])
    np.save(out / "tval.npy", t[val])
    np.save(out / "clim_rmse.npy", clim_rmse)
    dev = "cuda"
    for f in a.fam:
        cfg = {**BASE, **FAMS[f]}
        norm = Norm.fit(X[trn], Y[trn], t[trn], mode="gfs", st=st)
        W = windows(X, t, cfg["lags"])
        m, *_ = train_one(cfg, st, W[trn], Y[trn], t[trn], norm, seed=a.seed, device=dev, log=lambda *_: None)
        P = predict_members([m], norm, W[val], t[val], dev, base=norm.base(W[val], cfg["lags"], st))
        np.save(out / f"{f}_s{a.seed}.npy", P)
        print(f, "raw", round(score(P, Y[val], clim_rmse)[0], 4),
              "smooth", round(score(temporal_smooth(P, t[val], 0.33), Y[val], clim_rmse)[0], 4), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
