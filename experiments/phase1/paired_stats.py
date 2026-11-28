"""Paired uncertainty for key contrasts (same runs => paired differences).
Bootstrap 95% CIs, numpy only. Negative regret diff => first rule is better."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import windowed_betting_grid, early_stopping, cdsc

CONTRASTS = [("final", "trivial"), ("trivial", "cdsc"), ("trivial", "es"),
             ("ours_bet", "cdsc"), ("ours_bet", "es")]


def boot_ci(d, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--eps", type=float, default=0.0)
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "runs"
    dirs = sorted(root.glob(f"{a.dataset}_seed*"))
    if not dirs:
        print("no runs"); return
    N = np.load(dirs[0] / "logs.npz")["val01"].shape[0]
    ws = [w for w in (10, 20, 40, 80) if w < N]

    per = {k: {"regret": [], "saved": []} for k in
           ("ours_bet", "es", "cdsc", "trivial", "final")}
    for d in dirs:
        z = np.load(d / "logs.npz")
        v, te = z["val_err"], z["te_err"]
        oracle = float(np.min(te))
        stops = {"ours_bet": windowed_betting_grid(z["val01"], 0.05, ws, a.eps),
                 "es": early_stopping(v, 10),
                 "cdsc": cdsc(z["tr_err"], v, 10, 0.5, 5),
                 "trivial": None}
        for k, st in stops.items():
            s = N - 1 if st is None else int(min(st, N - 1))
            sel = int(np.argmin(v[:s + 1]))
            per[k]["regret"].append(float(te[sel]) - oracle)
            per[k]["saved"].append((N - 1 - s) / (N - 1))
        per["final"]["regret"].append(float(te[-1]) - oracle)
        per["final"]["saved"].append(0.0)

    rows = []
    for x, y in CONTRASTS:
        for metric in ("regret", "saved"):
            d = np.array(per[x][metric]) - np.array(per[y][metric])
            lo, hi = boot_ci(d)
            rows.append({"contrast": f"{x} - {y}", "metric": metric,
                         "mean_diff": d.mean(), "ci_lo": lo, "ci_hi": hi,
                         "win_rate": float((d < 0).mean()),
                         "excludes_0": (lo > 0) or (hi < 0)})
    df = pd.DataFrame(rows).round(5)
    print(f"=== {a.dataset} (n={len(dirs)}, eps={a.eps}) : paired bootstrap 95% CI ===")
    print(df.to_string(index=False))
    df.to_csv(root / f"paired_{a.dataset}_eps{a.eps}.csv", index=False)


if __name__ == "__main__":
    main()
