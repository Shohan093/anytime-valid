"""Phase 0: false-alarm control + accumulation + regret."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

from stopping_criterion.synthetic import SyntheticConfig, generate_run, population_risk
from stopping_criterion.criteria import (
    per_epoch_ztest, windowed_bonferroni, early_stopping, windowed_bonferroni_grid, windowed_betting_grid,
)

CONFIG = dict(
    n_runs=2000, n_epochs=150, n_val=1000, alpha=0.05,
    base_risk=0.30, step_size=0.15, tau=60, sigma_b=0.10,
    start=0.50, floor=0.20, decay=20.0, delta=0.002,
    es_patience=10, windows=(10, 20, 40, 80), seed=123,
)


def run_regime(regime, cfg):
    scfg = SyntheticConfig(
        n_epochs=cfg["n_epochs"], n_val=cfg["n_val"], regime=regime,
        base_risk=cfg["base_risk"], step_size=cfg["step_size"],
        tau=cfg["tau"], sigma_b=cfg["sigma_b"],
        start=cfg["start"], floor=cfg["floor"], decay=cfg["decay"], delta=cfg["delta"],
    )
    R = population_risk(scfg)
    Rmin, N = R.min(), cfg["n_epochs"]
    records = []
    for run in range(cfg["n_runs"]):
        rng = np.random.default_rng(cfg["seed"] + run)
        losses, val_loss, _ = generate_run(scfg, rng)
        stops = {
            "naive":    per_epoch_ztest(losses, cfg["alpha"], bonferroni=False),
            "ours":     per_epoch_ztest(losses, cfg["alpha"], bonferroni=True),
            "ours_win": windowed_bonferroni_grid(losses, cfg["alpha"], cfg["windows"]),
            "ours_bet": windowed_betting_grid(losses, cfg["alpha"], cfg["windows"]),
            "es":       early_stopping(val_loss, cfg["es_patience"]),
        }
        for rule, stop in stops.items():
            t_end = N - 1 if stop is None else stop
            t_sel = int(np.argmin(val_loss[:t_end + 1]))
            records.append({
                "regime": regime, "run": run, "rule": rule, "stop": stop,
                "regret_final": R[t_end] - Rmin,
                "regret_sel": R[t_sel] - Rmin,
            })
    return pd.DataFrame(records)


def summarize(df, regime, tau):
    rows = []
    for rule, g in df.groupby("rule"):
        fired = g["stop"].notna()
        base = {"rule": rule, "n": len(g),
                "regret_final": round(g["regret_final"].mean(), 4),
                "regret_sel": round(g["regret_sel"].mean(), 4)}
        if regime == "null":
            base["false_alarm_rate"] = fired.mean()
        else:
            correct = fired & (g["stop"] >= tau)
            early = fired & (g["stop"] < tau)
            base["power"] = correct.mean()
            base["pre_change_false"] = early.mean()
            base["mean_delay"] = (g.loc[correct, "stop"] - tau).mean()
        rows.append(base)
    return pd.DataFrame(rows)


def main():
    cfg = CONFIG
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("CONFIG:", cfg)
    all_runs = []
    for regime in ["null", "change", "gradual"]:
        df = run_regime(regime, cfg)
        all_runs.append(df)
        summary = summarize(df, regime, cfg["tau"])
        print(f"\n=== regime: {regime} ===")
        print(summary.to_string(index=False))
        summary.to_csv(out_dir / f"summary_{regime}.csv", index=False)
    pd.concat(all_runs, ignore_index=True).to_csv(out_dir / "per_run.csv", index=False)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
