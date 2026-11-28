"""Replay-only: sweep eps (improvement-exhaustion target) x alpha. No retraining."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import windowed_betting_grid, early_stopping, cdsc

EPS = (0.0, 0.0002, 0.0005, 0.001, 0.002)
ALPHAS = (0.05, 0.10)


def evaluate(stop, val_err, te_err):
    n = len(val_err); fired = stop is not None
    s = n - 1 if stop is None else int(min(stop, n - 1))
    sel = int(np.argmin(val_err[:s + 1]))
    return fired, float(te_err[sel]) - float(np.min(te_err)), (n - 1 - s) / (n - 1) if n > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "runs"
    dirs = sorted(root.glob(f"{a.dataset}_seed*"))
    if not dirs:
        print("no runs"); return
    runs = [np.load(d / "logs.npz") for d in dirs]
    N = runs[0]["val01"].shape[0]
    ws = [w for w in (10, 20, 40, 80) if w < N]

    rows = []
    for alpha in ALPHAS:
        for eps in EPS:
            f, r, s = [], [], []
            for z in runs:
                x, y, v = evaluate(windowed_betting_grid(z["val01"], alpha, ws, eps),
                                   z["val_err"], z["te_err"])
                f.append(x); r.append(y); s.append(v)
            rows.append({"alpha": alpha, "eps": eps, "fire_rate": np.mean(f),
                         "regret": np.mean(r), "saved": np.mean(s)})
    df = pd.DataFrame(rows).round(4)
    print(f"=== {a.dataset} (N={N}, runs={len(runs)}) : eps x alpha ===")
    print(df.to_string(index=False))
    ref = []
    for name, fn in (("es", lambda z: early_stopping(z["val_err"], 10)),
                     ("cdsc", lambda z: cdsc(z["tr_err"], z["val_err"], 10, 0.5, 5))):
        f, r, s = [], [], []
        for z in runs:
            x, y, v = evaluate(fn(z), z["val_err"], z["te_err"])
            f.append(x); r.append(y); s.append(v)
        ref.append({"rule": name, "fire_rate": np.mean(f), "regret": np.mean(r), "saved": np.mean(s)})
    print(pd.DataFrame(ref).round(4).to_string(index=False))
    df.to_csv(root / f"sweep_eps_{a.dataset}.csv", index=False)


if __name__ == "__main__":
    main()
