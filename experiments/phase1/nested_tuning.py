"""Nested, validation-tuned comparison (no test leakage).
Val examples split into A (stopping + checkpoint selection) and B (config scoring).
Each method picks its config by val_B error at the selected checkpoint;
we then report TEST regret and compute savings. Replay-only."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import windowed_betting_grid, early_stopping, cdsc


def configs(N):
    ws = [w for w in (10, 20, 40, 80) if w < N]
    out = {"ours": [], "es": [], "cdsc": []}
    for alpha in (0.05, 0.10):
        for eps in (0.0, 0.0002, 0.0005, 0.001, 0.002, 0.004):
            out["ours"].append(lambda vA, z, A=alpha, E=eps:
                               windowed_betting_grid(vA, A, ws, E))
    for p in (1, 2, 3, 5, 10, 15, 20, 30, 50):
        out["es"].append(lambda vA, z, P=p: early_stopping(z["valA_err"], P))
    for om in (5, 10, 20):
        for mu in (0.0, 0.3, 0.5, 0.7):
            for lam in (1, 3, 5, 10):
                out["cdsc"].append(lambda vA, z, O=om, M=mu, L=lam:
                                   cdsc(z["tr_err"], z["valA_err"], O, M, L))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "runs"
    dirs = sorted(root.glob(f"{a.dataset}_seed*"))
    if not dirs:
        print("no runs"); return
    runs = [np.load(d / "logs.npz") for d in dirs]
    N = runs[0]["val01"].shape[0]
    cfgs = configs(N)

    rows = []
    for method, fns in cfgs.items():
        regrets, saveds = [], []
        for z in runs:
            v01 = z["val01"]; m = v01.shape[1]
            idx = np.random.RandomState(0).permutation(m)
            A, B = idx[: m // 2], idx[m // 2:]
            vA, vB = v01[:, A], v01[:, B]
            zz = dict(z); zz["valA_err"] = vA.mean(axis=1)
            valB_err = vB.mean(axis=1); te = z["te_err"]
            best = None
            for fn in fns:
                stop = fn(vA, zz)
                s = N - 1 if stop is None else int(min(stop, N - 1))
                sel = int(np.argmin(zz["valA_err"][:s + 1]))
                score = float(valB_err[sel])            # validation-only score
                if best is None or score < best[0]:
                    best = (score, sel, s)
            _, sel, s = best
            regrets.append(float(te[sel]) - float(np.min(te)))
            saveds.append((N - 1 - s) / (N - 1) if N > 1 else 0.0)
        rows.append({"method": method, "n_configs": len(fns),
                     "regret": np.mean(regrets), "saved": np.mean(saveds)})
    df = pd.DataFrame(rows).round(4)
    print(f"=== {a.dataset} (N={N}, runs={len(runs)}) : VALIDATION-tuned (nested) ===")
    print(df.to_string(index=False))
    df.to_csv(root / f"nested_{a.dataset}.csv", index=False)


if __name__ == "__main__":
    main()
