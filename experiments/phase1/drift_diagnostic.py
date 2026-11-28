"""Corrected drift diagnostic: is there a detectable sustained rise in val risk?

Replaces the flawed average-slope measure. Reports per dataset:
  * peak windowed rise (raw max over t -- a noise-inflated UPPER bound on drift)
  * total rise after the apparent minimum (not max-selected, so less biased)
  * the EXACT detectability margin: max log-evidence / log-threshold.
    margin < 1  =>  the calibrated test cannot fire, by construction.
Replay-only; uses existing logs."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import betting_evalues_batch

GRID = (10, 20, 40, 80)


def diagnose(z, grid, alpha, eps):
    v01 = z["val01"]; v = z["val_err"]
    N, m = v01.shape
    ws = [w for w in grid if 0 < w < N and 0.0 < 0.5 - eps * w / 2.0 < 1.0]
    if not ws:
        return None, []
    n_tests = sum(N - w for w in ws)
    log_thr = float(np.log(n_tests / alpha))
    per_w = []
    for w in ws:
        D = v01[w:] - v01[:-w]
        mean_d = D.mean(axis=1)
        se = D.std(axis=1, ddof=1) / np.sqrt(m)
        safe = np.where(se == 0.0, np.inf, se)
        X = (D + 1.0) / 2.0
        logK = betting_evalues_batch(X, mu0=0.5 - eps * w / 2.0, return_log=True)
        fin = se[np.isfinite(safe)]
        per_w.append({"w": w,
                      "peak_rise": float(mean_d.max()),
                      "peak_rise_per_pt": float(mean_d.max()) / w,
                      "peak_z": float((mean_d / safe).max()),
                      "max_logK": float(logK.max()),
                      "median_se": float(np.median(fin)) if fin.size else float("nan")})
    k = int(np.argmin(v))
    s = {"n_eval": N, "m_val": m, "argmin": k,
         "total_rise": float(v[-1] - v[k]),
         "max_logK": max(p["max_logK"] for p in per_w),
         "log_threshold": log_thr,
         "peak_z": max(p["peak_z"] for p in per_w)}
    s["margin"] = s["max_logK"] / log_thr
    return s, per_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["digits", "mnist", "cifar10_noisy", "mrpc_bert-tiny"])
    ap.add_argument("--all", action="store_true",
                    help="diagnose every run family found in runs/ (overrides --datasets)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=0.0,
                    help="0 = overfitting-onset target; >0 = improvement-exhaustion")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "runs"

    if a.all:
        datasets = sorted({d.name.rsplit("_seed", 1)[0]
                           for d in root.iterdir()
                           if d.is_dir() and "_seed" in d.name})
        print(f"[all] discovered {len(datasets)} run families: {datasets}")
    else:
        datasets = a.datasets

    rows, wrows = [], []
    for ds in datasets:
        dirs = sorted(root.glob(f"{ds}_seed*"))
        if not dirs:
            print(f"[skip] no runs for {ds}")
            continue
        S, W = [], []
        for d in dirs:
            s, w = diagnose(np.load(d / "logs.npz"), GRID, a.alpha, a.eps)
            if s is not None:
                S.append(s); W.extend(w)
        if not S:
            continue
        sdf, wdf = pd.DataFrame(S), pd.DataFrame(W)
        rows.append({"dataset": ds, "runs": len(S), "n_eval": int(sdf.n_eval.iloc[0]),
                     "m_val": int(sdf.m_val.iloc[0]), "argmin_med": sdf.argmin.median(),
                     "total_rise_mean": sdf.total_rise.mean(),
                     "total_rise_min": sdf.total_rise.min(),
                     "peak_z_mean": sdf.peak_z.mean(),
                     "margin_mean": sdf.margin.mean(), "margin_max": sdf.margin.max(),
                     "log_thr": sdf.log_threshold.iloc[0]})
        g = (wdf.groupby("w")
                .agg(peak_rise=("peak_rise", "mean"), per_pt=("peak_rise_per_pt", "mean"),
                     peak_z=("peak_z", "mean"), median_se=("median_se", "mean"))
                .reset_index())
        g.insert(0, "dataset", ds); wrows.append(g)

    if not rows:
        print("No usable runs found; existing CSVs left untouched.")
        return

    new_sum = pd.DataFrame(rows)
    print(f"\n=== per-dataset (alpha={a.alpha}, eps={a.eps}) : margin<1 => cannot fire ===")
    print(new_sum.round(4).to_string(index=False))

    new_win = pd.concat(wrows, ignore_index=True) if wrows else None
    if new_win is not None:
        print("\n=== per-window peak rise (averaged over runs) ===")
        print(new_win.round(6).to_string(index=False))

    def merge_write(new_df, path, keys):
        """Replace only the rows just recomputed; preserve all other datasets."""
        if path.exists():
            old = pd.read_csv(path)
            keep = ~old.set_index(keys).index.isin(new_df.set_index(keys).index)
            new_df = pd.concat([old[keep], new_df], ignore_index=True)
        new_df = new_df.sort_values(keys).reset_index(drop=True)
        new_df.to_csv(path, index=False)
        return len(new_df)

    n_sum = merge_write(new_sum, root / f"drift_summary_eps{a.eps}.csv", ["dataset"])
    print(f"\nWrote drift_summary_eps{a.eps}.csv  ({n_sum} datasets total)")
    if new_win is not None:
        n_win = merge_write(new_win, root / f"drift_windows_eps{a.eps}.csv",
                            ["dataset", "w"])
        print(f"Wrote drift_windows_eps{a.eps}.csv  ({n_win} rows total)")


if __name__ == "__main__":
    main()
