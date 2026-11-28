"""Cross-regime DEFAULT robustness: is a method safe without per-dataset tuning?
Synthetic ground truth. Reports regret_sel per regime at FIXED configs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np, pandas as pd
from stopping_criterion.synthetic import SyntheticConfig, generate_run, population_risk
from stopping_criterion.criteria import windowed_betting_grid, early_stopping, cdsc

CFG = dict(n_runs=200, n_epochs=150, n_val=1000, alpha=0.05, sigma_b=0.10,
           start=0.5, floor=0.2, tau=60, delta=0.002, decay=20.0, seed=4242)
REGIMES = ("gradual", "change", "grokking", "double_descent")


def train_curve(N):
    t = np.arange(N, dtype=float); return 0.5 * np.exp(-t / 15) + 0.01


def main():
    N = CFG["n_epochs"]; ws = [w for w in (10, 20, 40, 80) if w < N]
    tr = train_curve(N)
    methods = {
        "ours(a=.05,eps=0)": lambda v, z: windowed_betting_grid(v, 0.05, ws, 0.0),
        "ours(a=.05,eps=1e-3)": lambda v, z: windowed_betting_grid(v, 0.05, ws, 0.001),
        "es(p=10)":  lambda v, z: early_stopping(z, 10),
        "es(p=50)":  lambda v, z: early_stopping(z, 50),
        "es(p=100)": lambda v, z: early_stopping(z, 100),
        "cdsc(10,.5,5)": lambda v, z: cdsc(tr, z, 10, 0.5, 5),
    }
    rows = []
    for regime in REGIMES:
        scfg = SyntheticConfig(n_epochs=N, n_val=CFG["n_val"], regime=regime,
                               sigma_b=CFG["sigma_b"], start=CFG["start"], floor=CFG["floor"],
                               tau=CFG["tau"], delta=CFG["delta"], decay=CFG["decay"])
        R = population_risk(scfg); Rmin = R.min()
        data = [generate_run(scfg, np.random.default_rng(CFG["seed"] + r))
                for r in range(CFG["n_runs"])]
        for name, fn in methods.items():
            regs, savs = [], []
            for v01, v, _ in data:
                stop = fn(v01, v)
                s = N - 1 if stop is None else int(min(stop, N - 1))
                sel = int(np.argmin(v[:s + 1]))
                regs.append(R[sel] - Rmin); savs.append((N - 1 - s) / (N - 1))
            rows.append({"regime": regime, "method": name,
                         "regret": np.mean(regs), "saved": np.mean(savs)})
    df = pd.DataFrame(rows).round(4)
    print("=== per-regime, FIXED configs ===")
    print(df.to_string(index=False))
    piv = df.pivot(index="method", columns="regime", values="regret")
    piv["WORST"] = piv.max(axis=1)
    print("\n=== worst-case regret across regimes ===")
    print(piv.round(4).to_string())
    out = Path(__file__).resolve().parent / "results"; out.mkdir(exist_ok=True)
    df.to_csv(out / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
