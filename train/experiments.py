"""
Experimentos de validación (corte temporal: últimas 2 semanas de junio, igual que el starter).

    python train/experiments.py --name unet_l3 --lags -2 -1 0
    python train/experiments.py --name unet_l5 --lags -2 -1 0 1 2 --epochs 40

Cada corrida agrega una fila a reports/experiments.csv.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from andescope.core import Norm, climatology, hour_of, predict_members, score, windows  # noqa: E402
from andescope.training import DEFAULT_CFG, train_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lags", type=int, nargs="+", default=DEFAULT_CFG["lags"])
    ap.add_argument("--enc_w", type=int, default=DEFAULT_CFG["enc_w"])
    ap.add_argument("--base", type=int, default=DEFAULT_CFG["base"])
    ap.add_argument("--emb", type=int, default=DEFAULT_CFG["emb"])
    ap.add_argument("--use_doy", action="store_true")
    ap.add_argument("--val_start", default="2024061600")
    ap.add_argument("--val_end", default="2024070100")
    ap.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs"])
    ap.add_argument("--bs", type=int, default=DEFAULT_CFG["bs"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    ap.add_argument("--wd", type=float, default=DEFAULT_CFG["wd"])
    ap.add_argument("--loss", default="mse", choices=["mse", "rmse"])
    ap.add_argument("--var_w", type=float, nargs=4, default=DEFAULT_CFG["var_w"])
    ap.add_argument("--use_last", action="store_true", help="evalúa la última época (como el modelo final)")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--target", default="clim", choices=["clim", "gfs", "hybrid"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULT_CFG}

    d = ROOT / "data"
    tr, st = np.load(d / "train.npz"), dict(np.load(d / "static.npz"))
    X, Y, t = tr["X"], tr["Y"], tr["times"].astype(str)
    val = (t >= a.val_start) & (t < a.val_end)
    trn = t < a.val_start
    norm = Norm.fit(X[trn], Y[trn], t[trn], mode=a.target, st=st)
    clim_rmse = np.sqrt(((climatology(Y[trn], t[trn])[hour_of(t[val])] - Y[val]) ** 2).mean(axis=(0, 1, 2)))
    W = windows(X, t, cfg["lags"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    models = []
    for s in a.seeds:
        m, _, best, hist = train_one(cfg, st, W[trn], Y[trn], t[trn], norm, seed=s, device=dev,
                                     W_val=W[val], Y_val=Y[val], t_val=t[val], clim_rmse_val=clim_rmse,
                                     keep_best=not a.use_last)
        models.append(m)
    sc, pv = score(predict_members(models, norm, W[val], t[val], dev, base=norm.base(W[val], cfg["lags"], st)),
                   Y[val], clim_rmse)
    from andescope.core import temporal_smooth
    Pv = predict_members(models, norm, W[val], t[val], dev, base=norm.base(W[val], cfg["lags"], st))
    for w_ in (0.15, 0.25, 0.33):
        print(f"    suavizado temporal w={w_}: {score(temporal_smooth(Pv, t[val], w_), Y[val], clim_rmse)[0]:.4f}")
    ratio = dict(zip(pv, (np.array(list(pv.values())) / clim_rmse).round(4).tolist()))
    print(f"\n>>> {a.name}: score val (ensamble {len(models)}) = {sc:.4f} · RMSE {pv} · RMSE/clim {ratio}")

    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    f = rep / "experiments.csv"
    new = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["fecha", "nombre", "score_val", "rmse_RH", "rmse_T", "rmse_U", "rmse_V",
                        "mejor_epoca", "seeds", "minutos", "config"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), a.name + ("_last" if a.use_last else ""), round(sc, 4), *pv.values(),
                    int(np.argmax(hist)) + 1, len(a.seeds), round((time.time() - t0) / 60, 1), json.dumps(cfg)])


if __name__ == "__main__":
    main()
