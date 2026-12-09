"""
Ajuste del postproceso temporal sobre la validación (16–30 jun 2024), con un modelo entrenado solo hasta el 15 jun.

    python train/tune_postprocess.py --target gfs --epochs 20

Guarda las predicciones de validación en reports/val_preds_<target>.npy para no reentrenar.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from andescope.core import Norm, climatology, hour_of, predict_members, score, windows  # noqa: E402
from andescope.training import DEFAULT_CFG, train_one  # noqa: E402


def smooth_kernel(Y, t, kernel, skip_hours=(23, 0, 1)):
    """Promedio ponderado con vecinos ±k horas (kernel simétrico, se renormaliza si faltan vecinos)."""
    ts = pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    K = len(kernel) // 2
    out = Y.copy()
    for i, k in enumerate(ts):
        if k.hour in skip_hours:
            continue
        acc, ws = 0, 0
        for d in range(-K, K + 1):
            j = pos.get(k + pd.Timedelta(hours=d))
            # no mezclar a través de las 00 UTC (discontinuidad de la data WRF)
            if j is None or (skip_hours and ts[j].hour == 0):
                continue
            acc = acc + kernel[d + K] * Y[j]
            ws += kernel[d + K]
        out[i] = acc / ws
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="gfs")
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    d = ROOT / "data"
    tr, st = np.load(d / "train.npz"), dict(np.load(d / "static.npz"))
    X, Y, t = tr["X"], tr["Y"], tr["times"].astype(str)
    val = t >= "2024061600"
    trn = ~val
    cfg = dict(DEFAULT_CFG, lags=[-2, -1, 0, 1, 2], epochs=a.epochs, target=a.target)
    norm = Norm.fit(X[trn], Y[trn], t[trn], mode=a.target, st=st)
    clim_rmse = np.sqrt(((climatology(Y[trn], t[trn])[hour_of(t[val])] - Y[val]) ** 2).mean(axis=(0, 1, 2)))
    W = windows(X, t, cfg["lags"])
    cache = ROOT / "reports" / f"val_preds_{a.target}.npy"
    if cache.exists():
        P = np.load(cache)
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m, _, _, _ = train_one(cfg, st, W[trn], Y[trn], t[trn], norm, seed=0, device=dev, log=lambda *x: None)
        P = predict_members([m], norm, W[val], t[val], dev, base=norm.base(W[val], cfg["lags"], st))
        np.save(cache, P)
    tv = t[val]
    print("sin suavizado:", round(score(P, Y[val], clim_rmse)[0], 4))
    kernels = {
        "3h [1,1,1]": [1, 1, 1],
        "5h [1,2,3,2,1]": [1, 2, 3, 2, 1],
        "5h plano": [1, 1, 1, 1, 1],
        "7h [1,2,3,4,3,2,1]": [1, 2, 3, 4, 3, 2, 1],
        "7h plano": [1] * 7,
        "9h triangular": [1, 2, 3, 4, 5, 4, 3, 2, 1],
    }
    for name, k in kernels.items():
        for skip in [(23, 0, 1), (0,), ()]:
            sc, pv = score(smooth_kernel(P, tv, np.array(k, float), skip), Y[val], clim_rmse)
            print(f"{name:22s} skip={str(skip):12s} score {sc:.4f} {pv}")


if __name__ == "__main__":
    main()
