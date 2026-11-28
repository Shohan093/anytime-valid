"""Replay-only sensitivity: alpha x window-grid sweep + drift diagnostic.
Uses existing logged runs (no retraining). Maps the guarantee/power/regret frontier."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import windowed_betting_grid, early_stopping, cdsc

ALPHAS = (0.05, 0.1, 0.2, 0.3)
GRIDS = ((10, 20, 40, 80), (20, 40), (40,))


def evaluate(stop, val_err, te_err):
    n = len(val_err); fired = stop is not None
    s = n - 1 if stop is None else int(min(stop, n - 1))
    sel = int(np.argmin(val_err[:s + 1]))
    return fired, float(te_err[sel]) - float(np.min(te_err)), (n - 1 - s) / (n - 1) if n > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent / "runs"
    dirs = sorted(root.glob(f"{args.dataset}_seed*"))
    if not dirs:
        print(f"No runs for {args.dataset}"); return
    runs = [np.load(d / "logs.npz") for d in dirs]
    N = runs[0]["val01"].shape[0]

    slopes, mins = [], []
    for z in runs:
        v = z["val_err"]; k = int(np.argmin(v)); mins.append(k)
        if N - 1 - k >= 5:
            slopes.append(float(np.polyfit(np.arange(k, N), v[k:], 1)[0]))
    print(f"N={N}, runs={len(runs)}")
    print(f"argmin val_err per run: {mins}")
    print(f"mean post-minimum drift/eval = {np.mean(slopes):.6f}  (synthetic gradual: 0.002)")

    rows = []
    for alpha in ALPHAS:
        for grid in GRIDS:
            ws = [w for w in grid if w < N]
            if not ws: continue
            f, r, s = [], [], []
            for z in runs:
                a, b, c = evaluate(windowed_betting_grid(z["val01"], alpha, ws),
                                   z["val_err"], z["te_err"])
                f.append(a); r.append(b); s.append(c)
            rows.append({"alpha": alpha, "windows": str(ws), "fire_rate": np.mean(f),
                         "regret": np.mean(r), "saved": np.mean(s)})
    df = pd.DataFrame(rows).round(4)
    print("\n=== ours_bet: alpha x window sweep ===")
    print(df.to_string(index=False))
    df.to_csv(root / f"sweep_{args.dataset}.csv", index=False)

    ref = []
    for name, fn in (("es", lambda z: early_stopping(z["val_err"], 10)),
                     ("cdsc", lambda z: cdsc(z["tr_err"], z["val_err"], 10, 0.5, 5))):
        f, r, s = [], [], []
        for z in runs:
            a, b, c = evaluate(fn(z), z["val_err"], z["te_err"])
            f.append(a); r.append(b); s.append(c)
        ref.append({"rule": name, "fire_rate": np.mean(f), "regret": np.mean(r), "saved": np.mean(s)})
    print("\n=== reference (no alpha) ===")
    print(pd.DataFrame(ref).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
