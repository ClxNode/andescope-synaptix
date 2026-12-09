"""
Genera submission.csv a partir de los pesos en models/ con EXACTAMENTE el mismo Predictor que usa el producto.

    python train/make_submission.py                         # models/ -> train/submission.csv
    python train/make_submission.py --out submissions/x.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from andescope.core import VARS, Predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "train" / "submission.csv"))
    a = ap.parse_args()

    d = ROOT / "data"
    st = dict(np.load(d / "static.npz"))
    te = np.load(d / "test.npz")
    X, t = te["X"], te["times"].astype(str)

    t0 = time.time()
    pr = Predictor(a.models, st)
    P = pr.predict(X, t)
    print(f"Predicción {P.shape} con {len(pr.models)} redes en {time.time() - t0:.1f}s")
    assert P.shape == (len(X), 70, 35, 4) and np.isfinite(P).all()

    sample = pd.read_csv(d / "sample_submission.csv")
    parts = sample["id"].str.split("_", expand=True)
    pos = {k: i for i, k in enumerate(t)}
    ti = parts[0].map(pos).values
    r, c = parts[1].astype(int).values, parts[2].astype(int).values
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P[ti, r, c, k].round(3)
    assert sub["id"].equals(sample["id"]) and not sub.isna().any().any()
    sub.to_csv(a.out, index=False)
    print("Guardado:", a.out, sub.shape)


if __name__ == "__main__":
    main()
