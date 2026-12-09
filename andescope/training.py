"""Bucle de entrenamiento de ANDESCOPE (lo usan train/experiments.py y el notebook de submission)."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .core import Norm, build_model, doy_of, hour_of, predict_members, score

DEFAULT_CFG = dict(lags=[-2, -1, 0], enc_w=64, base=48, emb=8,
                   use_doy=False, epochs=30, bs=32, lr=2e-3, wd=1e-4, loss="mse", var_w=[1, 1, 1, 1], noise=0.0, target="clim")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(cfg, st, W, Y, t, norm: Norm, seed=0, device="cuda",
              W_val=None, Y_val=None, t_val=None, clim_rmse_val=None, log=print, keep_best=True):
    """
    Entrena un miembro. Si se da validación, guarda el mejor estado por score;
    si no, devuelve el estado de la última época (entrenamiento final sobre toda la data).
    """
    set_seed(seed)
    model = build_model(cfg, st).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * int(np.ceil(len(W) / cfg["bs"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps)

    clim = torch.tensor(norm.clim, device=device)
    Bn = norm.base(W, cfg["lags"], st)
    Bt = torch.tensor(Bn, device=device) if Bn is not None else None
    B_val = norm.base(W_val, cfg["lags"], st) if W_val is not None else None
    asd = torch.tensor(norm.anom_sd, device=device)
    vw = torch.tensor(cfg["var_w"], dtype=torch.float32, device=device)
    Wn = torch.tensor((W - norm.mu_x) / norm.sd_x, dtype=torch.float32, device=device)
    Yt = torch.tensor(Y, dtype=torch.float32, device=device)
    H = torch.tensor(hour_of(t), device=device)
    D = torch.tensor(doy_of(t), dtype=torch.float32, device=device)

    best, best_state, hist = -9e9, None, []
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(W), device=device)
        tot = 0.0
        for s in range(0, len(W), cfg["bs"]):
            b = perm[s:s + cfg["bs"]]
            h = H[b]
            y = (Yt[b] - clim[h] - (Bt[b] if Bt is not None else 0)) / asd
            xb = Wn[b]
            if cfg.get("noise", 0) > 0:      # aumento: ruido gaussiano en el GFS normalizado
                xb = xb + cfg["noise"] * torch.randn_like(xb)
            p = model(xb, h.float(), D[b])
            mse_v = ((p - y) ** 2).mean(dim=(0, 1, 2))
            loss = (vw * mse_v).sum() / vw.sum() if cfg["loss"] == "mse" else (vw * (mse_v + 1e-8).sqrt()).sum() / vw.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        msg = f"seed {seed} · época {ep + 1:02d} · loss {tot / len(W):.4f}"
        if W_val is not None:
            sc, pv = score(predict_members([model], norm, W_val, t_val, device, base=B_val), Y_val, clim_rmse_val)
            hist.append(sc)
            if sc > best:
                best, best_state = sc, {k: v.detach().clone() for k, v in model.state_dict().items()}
            msg += f" · val {sc:.4f} {pv}"
        log(msg + f" · {time.time() - t0:.1f}s")
    if best_state is None or not keep_best:
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        model.load_state_dict(best_state)
    return model, best_state, best, hist
