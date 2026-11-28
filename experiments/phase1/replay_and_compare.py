"""Phase 1 — Replay logged runs with all stopping criteria + reference baselines.

Real data has no ground-truth null, so false-alarm control is NOT measured here.
Reported: test error of the selected checkpoint, regret vs the oracle-best epoch,
compute saved. Reference baselines:
  trivial : never stop, best-val checkpoint over the full run
  final   : last-epoch model, no checkpoint selection
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from stopping_criterion.criteria import (
    per_epoch_ztest, windowed_bonferroni_grid, windowed_betting_grid,
    early_stopping, cdsc,
)

CFG = dict(alpha=0.05, windows=(10, 20, 40, 80), eps=0.0,
           es_patience=10, cdsc_omega=10, cdsc_mu=0.5, cdsc_lam=5)


def evaluate_stop(stop, val_metric, test_metric):
    n = len(val_metric)
    fired = stop is not None
    s = n - 1 if stop is None else int(min(stop, n - 1))
    sel = int(np.argmin(val_metric[:s + 1]))
    t = float(test_metric[sel])
    return dict(fired=fired, stop=s, selected=sel, test_sel=t,
                regret=t - float(np.min(test_metric)),
                saved=(n - 1 - s) / (n - 1) if n > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="digits")
    ap.add_argument("--eps", type=float, default=None)
    args = ap.parse_args()
    eps = CFG["eps"] if args.eps is None else args.eps
    root = Path(__file__).resolve().parent / "runs"
    dirs = sorted(root.glob(f"{args.dataset}_seed*"))
    if not dirs:
        print(f"No runs for '{args.dataset}'."); return
    n_epochs = np.load(dirs[0] / "logs.npz")["val01"].shape[0]
    ws = [w for w in CFG["windows"] if w < n_epochs]

    records = []
    for d in dirs:
        z = np.load(d / "logs.npz")
        val01, val_err, tr_err, te_err = z["val01"], z["val_err"], z["tr_err"], z["te_err"]
        rules = {
            "naive":    per_epoch_ztest(val01, CFG["alpha"], bonferroni=False),
            "ours":     per_epoch_ztest(val01, CFG["alpha"], bonferroni=True),
            "ours_win": windowed_bonferroni_grid(val01, CFG["alpha"], ws),
            "ours_bet": windowed_betting_grid(val01, CFG["alpha"], ws, eps),
            "es":       early_stopping(val_err, CFG["es_patience"]),
            "cdsc":     cdsc(tr_err, val_err, CFG["cdsc_omega"], CFG["cdsc_mu"], CFG["cdsc_lam"]),
            "trivial":  None,
        }
        for rule, stop in rules.items():
            records.append({"dataset": args.dataset, "run": d.name, "rule": rule,
                            **evaluate_stop(stop, val_err, te_err)})
        n = len(val_err)
        records.append({"dataset": args.dataset, "run": d.name, "rule": "final",
                        "fired": True, "stop": n - 1, "selected": n - 1,
                        "test_sel": float(te_err[-1]),
                        "regret": float(te_err[-1] - np.min(te_err)), "saved": 0.0})

    df = pd.DataFrame(records)
    summ = (df.groupby("rule")
              .agg(test_sel=("test_sel", "mean"), regret=("regret", "mean"),
                   saved=("saved", "mean"), fire_rate=("fired", "mean"),
                   n=("test_sel", "size")).round(4).reset_index())
    print(f"\n=== {args.dataset} ({len(dirs)} runs, N={n_epochs}, eps={eps}) ===")
    print(summ.to_string(index=False))
    summ.to_csv(root / f"summary_{args.dataset}.csv", index=False)
    df.to_csv(root / f"per_run_{args.dataset}.csv", index=False)


if __name__ == "__main__":
    main()
