"""Diagnostic: how much error budget does Bonferroni waste under dependence?
Calibrate the null max-e-value threshold, then compare on fresh seeds.
NOT a deployable method: calibration is valid only for the simulated null."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import pandas as pd
from stopping_criterion.synthetic import SyntheticConfig, generate_run
from stopping_criterion.criteria import max_betting_evalue, windowed_betting_threshold

CFG = dict(n_cal=4000, n_eval=1000, n_epochs=150, n_val=1000, alpha=0.05,
           base_risk=0.30, sigma_b=0.10, start=0.50, floor=0.20, decay=20.0,
           delta=0.002, tau=60, windows=(10, 20, 40, 80), seed=777)

def make_cfg(regime):
    return SyntheticConfig(n_epochs=CFG["n_epochs"], n_val=CFG["n_val"], regime=regime,
                           base_risk=CFG["base_risk"], tau=CFG["tau"], sigma_b=CFG["sigma_b"],
                           start=CFG["start"], floor=CFG["floor"], decay=CFG["decay"],
                           delta=CFG["delta"])

def main():
    windows = CFG["windows"]
    n_tests = sum(CFG["n_epochs"] - w for w in windows)
    bonf = n_tests / CFG["alpha"]

    scfg = make_cfg("null")
    maxKs = np.array([max_betting_evalue(generate_run(scfg, np.random.default_rng(CFG["seed"] + r))[0],
                                         windows) for r in range(CFG["n_cal"])])
    c_alpha = float(np.quantile(maxKs, 1 - CFG["alpha"]))
    print(f"Bonferroni threshold: {bonf:.1f} | calibrated c_alpha: {c_alpha:.2f} "
          f"| slack factor: {bonf / c_alpha:.1f}x")
    print("max-K quantiles:", {q: round(float(np.quantile(maxKs, q)), 2)
                               for q in (0.5, 0.9, 0.95, 0.99)})

    rows = []
    for regime in ("null", "gradual"):
        scfg = make_cfg(regime)
        for name, thresh in (("bonferroni", bonf), ("calibrated", c_alpha)):
            stops = [windowed_betting_threshold(
                         generate_run(scfg, np.random.default_rng(CFG["seed"] + 100000 + r))[0],
                         windows, thresh) for r in range(CFG["n_eval"])]
            row = {"regime": regime, "threshold": name, "value": round(thresh, 1)}
            if regime == "null":
                row["false_alarm"] = np.mean([s is not None for s in stops])
            else:
                post = [s for s in stops if s is not None and s >= CFG["tau"]]
                pre = [s for s in stops if s is not None and s < CFG["tau"]]
                row["power"] = len(post) / len(stops)
                row["pre_false"] = len(pre) / len(stops)
                row["mean_delay"] = np.mean([s - CFG["tau"] for s in post]) if post else float("nan")
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    main()
