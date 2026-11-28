"""Phase 0 stress tests: double descent, grokking, small-val sweep.
Ground-truth verification of the scope limitation (double descent), the
false-alarm-control advantage (grokking), and power-vs-m scaling."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np, pandas as pd
from stopping_criterion.synthetic import SyntheticConfig, generate_run, population_risk
from stopping_criterion.criteria import (windowed_bonferroni_grid, windowed_betting_grid,
                                         early_stopping, cdsc)

CFG = dict(n_runs=300, n_epochs=150, n_val=1000, alpha=0.05, sigma_b=0.10,
           start=0.5, floor=0.2, tau=60, delta=0.002, decay=20.0,
           windows=(10, 20, 40, 80), es_patience=10,
           cdsc_omega=10, cdsc_mu=0.5, cdsc_lam=5, seed=999)


def train_curve(N):
    t = np.arange(N, dtype=float)
    return 0.5 * np.exp(-t / 15) + 0.01   # training keeps improving (for CDSC)


def make_cfg(regime, n_val):
    return SyntheticConfig(n_epochs=CFG["n_epochs"], n_val=n_val, regime=regime,
                           sigma_b=CFG["sigma_b"], start=CFG["start"], floor=CFG["floor"],
                           tau=CFG["tau"], delta=CFG["delta"], decay=CFG["decay"])


def run_regime(regime, n_val):
    scfg = make_cfg(regime, n_val)
    R = population_risk(scfg); Rmin = R.min(); N = CFG["n_epochs"]
    tr = train_curve(N)
    windows = [w for w in CFG["windows"] if w < N]
    recs = []
    for run in range(CFG["n_runs"]):
        rng = np.random.default_rng(CFG["seed"] + run)
        losses, val_err, _ = generate_run(scfg, rng)
        stops = {
            "ours_bet": windowed_betting_grid(losses, CFG["alpha"], windows),
            "ours_win": windowed_bonferroni_grid(losses, CFG["alpha"], windows),
            "es":       early_stopping(val_err, CFG["es_patience"]),
            "cdsc":     cdsc(tr, val_err, CFG["cdsc_omega"], CFG["cdsc_mu"], CFG["cdsc_lam"]),
        }
        for rule, stop in stops.items():
            t_end = N - 1 if stop is None else stop
            sel = int(np.argmin(val_err[:t_end + 1]))
            recs.append({"regime": regime, "rule": rule, "fired": stop is not None,
                         "stop": t_end, "regret_sel": R[sel] - Rmin,
                         "regret_final": R[t_end] - Rmin})
    return pd.DataFrame(recs)


def main():
    out = Path(__file__).resolve().parent / "results"; out.mkdir(exist_ok=True)
    df = pd.concat([run_regime(r, CFG["n_val"]) for r in ("double_descent", "grokking")],
                   ignore_index=True)
    summ = (df.groupby(["regime", "rule"])
              .agg(fire_rate=("fired", "mean"), regret_sel=("regret_sel", "mean"),
                   regret_final=("regret_final", "mean"), mean_stop=("stop", "mean"),
                   n=("fired", "size")).round(4).reset_index())
    print("=== Stress: double descent & grokking ===")
    print(summ.to_string(index=False))
    summ.to_csv(out / "summary_stress.csv", index=False)

    rows = []
    for m in (100, 200, 500, 1000, 2000):
        scfg = make_cfg("gradual", m); N = CFG["n_epochs"]
        windows = [w for w in CFG["windows"] if w < N]
        fires, delays = [], []
        for run in range(CFG["n_runs"]):
            rng = np.random.default_rng(CFG["seed"] + run)
            losses, val_err, _ = generate_run(scfg, rng)
            stop = windowed_betting_grid(losses, CFG["alpha"], windows)
            if stop is not None and stop >= CFG["tau"]:
                fires.append(1); delays.append(stop - CFG["tau"])
            else:
                fires.append(0)
        rows.append({"m": m, "power": np.mean(fires),
                     "mean_delay": np.mean(delays) if delays else float("nan")})
    sweep = pd.DataFrame(rows).round(4)
    print("\n=== Small-m sweep (gradual, ours_bet) ===")
    print(sweep.to_string(index=False))
    sweep.to_csv(out / "summary_smallm.csv", index=False)


if __name__ == "__main__":
    main()
