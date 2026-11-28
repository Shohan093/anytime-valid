"""Fair frontier comparison: sweep ALL methods' parameters, then compare
regret at matched compute savings. Equal treatment; no single-config cherry-pick.
Replay-only (uses existing logs)."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import windowed_betting_grid, early_stopping, cdsc

TARGETS = (0.3, 0.5, 0.6, 0.7, 0.8)

def evaluate(stop, val_err, te_err):
    n = len(val_err)
    s = n - 1 if stop is None else int(min(stop, n - 1))
    sel = int(np.argmin(val_err[:s + 1]))
    return float(te_err[sel]) - float(np.min(te_err)), (n - 1 - s) / (n - 1) if n > 1 else 0.0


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

    configs = {"ours": [], "es": [], "cdsc": []}
    for alpha in (0.05, 0.10):
        for eps in (0.0, 0.0002, 0.0005, 0.001, 0.002, 0.004):
            configs["ours"].append(lambda z, A=alpha, E=eps:
                                   windowed_betting_grid(z["val01"], A, ws, E))
    for p in (1, 2, 3, 5, 10, 15, 20, 30, 50):
        configs["es"].append(lambda z, P=p: early_stopping(z["val_err"], P))
    for om in (5, 10, 20):
        for mu in (0.0, 0.3, 0.5, 0.7):
            for lam in (1, 3, 5, 10):
                configs["cdsc"].append(lambda z, O=om, M=mu, L=lam:
                                       cdsc(z["tr_err"], z["val_err"], O, M, L))

    rows = []
    for method, fns in configs.items():
        pts = []
        for fn in fns:
            r, s = [], []
            for z in runs:
                x, y = evaluate(fn(z), z["val_err"], z["te_err"])
                r.append(x); s.append(y)
            pts.append((float(np.mean(s)), float(np.mean(r))))
        row = {"method": method, "n_configs": len(fns)}
        for t in TARGETS:
            ok = [r for s, r in pts if s >= t]
            row[f"regret@saved>={t:.1f}"] = min(ok) if ok else float("nan")
        rows.append(row)
    df = pd.DataFrame(rows).round(4)
    print(f"=== {a.dataset} (N={N}, runs={len(runs)}) : best regret at matched savings ===")
    print(df.to_string(index=False))
    df.to_csv(root / f"frontier_{a.dataset}.csv", index=False)


if __name__ == "__main__":
    main()
