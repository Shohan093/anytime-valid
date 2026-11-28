"""Regenerate ALL figures from saved CSV results (no hardcoded measurements).
Synthetic risk curves in Fig.4 are model specifications, not results; their
stopping times are read from summary_stress.csv."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.8,
})

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
P0 = HERE.parent / "phase0" / "results"
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)

C_OURS, C_ES, C_CDSC = "#1f77b4", "#ff7f0e", "#2ca02c"
C_HURTS, C_NEUTRAL, C_HELPS = "#d62728", "#7f7f7f", "#1f77b4"

BASE = ["digits", "mnist", "cifar10", "rte_bert-tiny", "mrpc_bert-tiny", "cifar10_noisy"]
PRETTY = {"digits": "digits", "mnist": "MNIST", "cifar10": "CIFAR-10",
          "rte_bert-tiny": "RTE", "mrpc_bert-tiny": "MRPC",
          "cifar10_noisy": "CIFAR-10 (20% noise)"}
DIGITS_SWEEP = ["digits", "digits_n10", "digits_n20", "digits_n40"]
CIFAR_SWEEP = ["cifar10", "cifar10_n10", "cifar10_n20", "cifar10_n40"]


def need(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the corresponding experiment first.")
    return path


def drift(eps=0.0):
    return pd.read_csv(need(RUNS / f"drift_summary_eps{eps}.csv")).set_index("dataset")


def paired(ds, eps=0.0):
    return pd.read_csv(need(RUNS / f"paired_{ds}_eps{eps}.csv")).set_index(["contrast", "metric"])


def pv(df, contrast, metric):
    r = df.loc[(contrast, metric)]
    return float(r["mean_diff"]), float(r["ci_lo"]), float(r["ci_hi"])


def replay(ds):
    return pd.read_csv(need(RUNS / f"summary_{ds}.csv")).set_index("rule")


def savings(ds):
    """trivial saves 0 by construction, so baselines follow from paired diffs."""
    p = paired(ds)
    cdsc = -pv(p, "trivial - cdsc", "saved")[0]
    es = -pv(p, "trivial - es", "saved")[0]
    ours = cdsc + pv(p, "ours_bet - cdsc", "saved")[0]
    return ours, es, cdsc


def selection(ds):
    return pv(paired(ds), "final - trivial", "regret")


# ======================================================================
def fig1():
    d = drift()
    ms, fr, names = [], [], []
    for ds in BASE:
        ms.append(float(d.loc[ds, "margin_max"]))
        fr.append(float(replay(ds).loc["ours_bet", "fire_rate"]))
        names.append(PRETTY[ds])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(ms, fr, color=C_OURS, s=100, edgecolors="black", zorder=5)
    offs = [12, 12, -18, 12, 12, 12]
    for i, t in enumerate(names):
        ax.annotate(t, (ms[i], fr[i]), textcoords="offset points",
                    xytext=(0, offs[i]), ha="center", fontsize=10.5)
    ax.axvline(1.0, color="red", ls="--", lw=2, label=r"Detection threshold ($M=1$)")
    ax.set_xscale("log"); ax.set_xlim(0.1, 10); ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xlabel(r"Detectability margin $M_{\max}$ [log scale]")
    ax.set_ylabel("Fire rate of calibrated rule")
    # ax.set_title("Figure 1: Margin predicts firing")
    ax.legend(loc="best")
    fig.savefig(OUT / "fig1_margin_vs_fire.pdf");
    fig.savefig(OUT / "fig1_margin_vs_fire.png", dpi=300);
    plt.close(fig)


def fig2():
    d = drift()
    groups = [("Base datasets", ["mnist", "digits", "cifar10"], "tab:blue", "o"),
              ("GLUE (transformers)", ["mrpc_bert-tiny", "rte_bert-tiny"], "tab:green", "o"),
              ("Digits + noise", DIGITS_SWEEP[1:], "tab:red", "^"),
              ("CIFAR + noise", CIFAR_SWEEP[1:], "tab:orange", "s")]
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for label, dss, c, mk in groups:
        X, Y, L, H = [], [], [], []
        for ds in dss:
            mu, lo, hi = selection(ds)
            X.append(float(d.loc[ds, "total_rise_mean"])); Y.append(mu)
            L.append(mu - lo); H.append(hi - mu)
        ax.errorbar(X, Y, yerr=[L, H], fmt=mk, color=c, ecolor=c,
                    elinewidth=1.6, capsize=4, markersize=9,
                    markeredgecolor="black", markeredgewidth=0.5,
                    zorder=3, label=label)
    # noise-rate identifiers only (categorical, not CI text)
    for fam, dss, c in (("Digits", DIGITS_SWEEP[1:], "tab:red"),
                        ("CIFAR", CIFAR_SWEEP[1:], "tab:orange")):
        for ds in dss:
            mu, _, _ = selection(ds)
            dx = -26 if fam == "Digits" else 14
            ax.annotate(ds.split("_n")[1] + "%",
                        (float(d.loc[ds, "total_rise_mean"]), mu),
                        textcoords="offset points", xytext=(dx, 0),
                        ha="right" if dx < 0 else "left", va="center",
                        fontsize=10, color=c)
    ax.axhline(0, color="black", lw=1.2)
    ax.axhspan(-0.006, 0.006, color="gray", alpha=0.10, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel(r"Overfitting severity $\bar{\Delta}_{\mathrm{tot}}$ [log scale]")
    ax.set_ylabel("Selection value\nregret(final) $-$ regret(trivial)")
    ax.legend(loc="best", framealpha=0.9)
    fig.savefig(OUT / "fig2_severity_vs_selection.pdf");
    fig.savefig(OUT / "fig2_severity_vs_selection.png", dpi=300);
    plt.close(fig)


def fig3():
    targets = [0.3, 0.5, 0.6, 0.7]
    cols = [f"regret@saved>={t:.1f}" for t in targets]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, ds, title in ((axes[0], "mrpc_bert-tiny", "MRPC (bert-tiny)"),
                          (axes[1], "digits", "Digits (MLP)")):
        f = pd.read_csv(need(RUNS / f"frontier_{ds}.csv")).set_index("method")
        for m, c, mk, lbl in (("ours", C_OURS, "o", "Ours (calibrated)"),
                              ("es", C_ES, "s", "Early stopping"),
                              ("cdsc", C_CDSC, "^", "CDSC")):
            ax.plot(targets, f.loc[m, cols].astype(float).values,
                    marker=mk, color=c, label=lbl)
        ax.set_xlabel("Compute savings"); ax.set_title(title)
        ax.set_xticks(targets); ax.invert_yaxis(); ax.legend(loc="best")
    axes[0].set_ylabel("Best achievable regret")
    # fig.suptitle("Figure 3: Compute--regret frontier (oracle tuning)", fontsize=15, y=1.03)
    fig.tight_layout(); fig.savefig(OUT / "fig3_frontier.pdf");
    fig.tight_layout(); fig.savefig(OUT / "fig3_frontier.png", dpi=300);
    plt.close(fig)


def fig4():
    s = pd.read_csv(need(P0 / "summary_stress.csv"))
    stop = {(r.regime, r.rule): float(r.mean_stop) for r in s.itertuples()}
    reg = {(r.regime, r.rule): float(r.regret_sel) for r in s.itertuples()}
    t = np.arange(150)
    grok = np.full(150, 0.50); grok[75:85] = np.linspace(0.50, 0.10, 10); grok[85:] = 0.10
    dd = np.concatenate([np.linspace(0.50, 0.20, 40),
                         np.linspace(0.20, 0.35, 40),
                         np.linspace(0.35, 0.10, 70)])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    a1.plot(t, grok, color="black", lw=2, label="True population risk")
    a1.axvline(stop[("grokking", "es")], color=C_ES, ls="--", alpha=0.85,
               label=f"ES stop (regret {reg[('grokking','es')]:.2f})")
    a1.axvline(stop[("grokking", "cdsc")], color=C_CDSC, ls=":", lw=2.5, alpha=0.85,
               label=f"CDSC stop (regret {reg[('grokking','cdsc')]:.2f})")
    a1.axvline(stop[("grokking", "ours_bet")], color=C_OURS, alpha=0.85,
               label=f"Ours: restraint (regret {reg[('grokking','ours_bet')]:.2f})")
    a1.set_xlabel("Epoch"); a1.set_ylabel("Risk"); a1.set_ylim(0, 0.6)
    a1.set_title("Grokking"); a1.legend(loc="best")
    a2.plot(t, dd, color="black", lw=2, label="True population risk")
    for rule, c, ls, lbl in (("ours_bet", C_OURS, "-", "Ours"),
                             ("es", C_ES, "--", "ES"),
                             ("cdsc", C_CDSC, ":", "CDSC")):
        a2.axvline(stop[("double_descent", rule)], color=c, ls=ls, lw=2.5, alpha=0.9,
                   label=f"{lbl} stop (regret {reg[('double_descent',rule)]:.3f})")
    a2.set_xlabel("Epoch"); a2.set_ylim(0, 0.6)
    a2.set_title("Double descent"); a2.legend(loc="best")
    # fig.suptitle("Figure 4: Synthetic stress regimes", fontsize=15, y=1.03)
    fig.tight_layout(); fig.savefig(OUT / "fig4_synthetic_stress.pdf");
    fig.tight_layout(); fig.savefig(OUT / "fig4_synthetic_stress.png", dpi=300);
    plt.close(fig)


def fig5():
    d = drift()
    order = sorted(BASE, key=lambda ds: float(d.loc[ds, "total_rise_mean"]))
    n = len(order)
    y = np.arange(n)[::-1]

    fig, (axb, axp) = plt.subplots(
        1, 2, figsize=(8.8, 4.2), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 2.2], "wspace": 0.06})

    # (a) severity: bar length, log axis
    sev = [float(d.loc[ds, "total_rise_mean"]) for ds in order]
    axb.barh(y, sev, height=0.5, color="#8c564b", alpha=0.85,
             edgecolor="black", linewidth=0.5, zorder=3)
    axb.set_xscale("log")
    axb.set_xlim(1e-3, 1e-1)
    axb.set_yticks(y); axb.set_yticklabels([PRETTY[ds] for ds in order])
    axb.set_ylim(-0.6, n - 0.4)
    axb.set_xlabel(r"$\bar{\Delta}_{\mathrm{tot}}$ [log]")
    axb.set_title("(a) Overfitting severity", loc="left", fontsize=11)
    axb.grid(axis="y", alpha=0)

    # (b) forest: position = mean, error bar = 95% CI, colour/shape = verdict
    styles = {"hurts": (C_HURTS, "v"), "neutral": (C_NEUTRAL, "o"),
              "helps": (C_HELPS, "^")}
    axp.set_xlim(-0.012, 0.070)
    axp.axvspan(-0.012, 0.0, color=C_HURTS, alpha=0.07, zorder=0)
    for i, ds in enumerate(order):
        mu, lo, hi = selection(ds)
        verdict = "hurts" if hi < 0 else ("helps" if lo > 0 else "neutral")
        c, mk = styles[verdict]
        axp.errorbar(mu, y[i], xerr=[[mu - lo], [hi - mu]], fmt=mk,
                     color=c, ecolor=c, elinewidth=2.4, capsize=5,
                     markersize=9, markeredgecolor="black",
                     markeredgewidth=0.6, zorder=3)
    axp.axvline(0, color="black", lw=1.4, zorder=2)
    axp.set_ylim(-0.6, n - 0.4)
    axp.set_xlabel("Selection value: regret(final) $-$ regret(trivial)")
    axp.set_title("(b) Effect size with paired 95% CI", loc="left", fontsize=11)
    axp.grid(axis="y", alpha=0)

    handles = [Line2D([0], [0], marker=styles[v][1], color="w",
                      markerfacecolor=styles[v][0], markeredgecolor="black",
                      markersize=9, label=v)
               for v in ("hurts", "neutral", "helps")]
    axp.legend(handles=handles, loc="best", title="Verdict",
               framealpha=0.9, title_fontsize=10)
    fig.savefig(OUT / "fig5_selection_forest.pdf");
    fig.savefig(OUT / "fig5_selection_forest.png", dpi=300);
    plt.close(fig)


def fig6():
    d = drift()
    x = np.arange(4)
    noise = ["0%", "10%", "20%", "40%"]
    families = (("digits (MLP)", DIGITS_SWEEP),
                ("CIFAR-10 (CNN)", CIFAR_SWEEP))

    with plt.rc_context({"font.size": 13, "axes.labelsize": 13,
                         "axes.titlesize": 13, "xtick.labelsize": 12,
                         "ytick.labelsize": 12}):
        fig, axes = plt.subplots(2, 4, figsize=(11.0, 4.8))

        for r, (name, dss) in enumerate(families):
            mm = np.array([float(d.loc[k, "margin_mean"]) for k in dss])
            mx = np.array([float(d.loc[k, "margin_max"]) for k in dss])
            rise = np.array([float(d.loc[k, "total_rise_mean"]) for k in dss])
            sel = [selection(k) for k in dss]
            sv = [savings(k) for k in dss]

            # (a/e) margin: mean line, shaded mean-to-max envelope
            ax = axes[r, 0]
            ax.fill_between(x, mm, mx, color=C_OURS, alpha=0.22, linewidth=0, zorder=2)
            ax.plot(x, mx, "--", color=C_OURS, lw=1.1, alpha=0.65, zorder=3)
            ax.plot(x, mm, "o-", color=C_OURS, markersize=5.5,
                    markeredgecolor="black", markeredgewidth=0.4, zorder=4)
            ax.axhline(1, color="red", ls="--", lw=1.4, zorder=1)
            ax.set_ylabel("Margin")
            ax.set_title("(a) Margin" if r == 0 else "(e) Margin", loc="left")
            ax.set_xlim(-0.2, 3.2)

            # (b/f) severity
            ax = axes[r, 1]
            ax.plot(x, rise, "s-", color="#8c564b", markersize=5.5,
                    markeredgecolor="black", markeredgewidth=0.4)
            ax.set_ylabel(r"$\bar{\Delta}_{\mathrm{tot}}$")
            ax.set_title("(b) Severity" if r == 0 else "(f) Severity", loc="left")
            ax.set_xlim(-0.2, 3.2); ax.margins(y=0.15)

            # (c/g) selection value: shaded CI band
            ax = axes[r, 2]
            mu = np.array([s[0] for s in sel])
            lo = np.array([s[1] for s in sel]); hi = np.array([s[2] for s in sel])
            ax.fill_between(x, lo, hi, color="#9467bd", alpha=0.28,
                            linewidth=0, zorder=2)
            ax.plot(x, mu, "D-", color="#9467bd", markersize=5.5,
                    markeredgecolor="black", markeredgewidth=0.4, zorder=3)
            ax.axhline(0, color="black", lw=1.1, zorder=1)
            ax.set_ylabel("Selection value")
            ax.set_title("(c) Selection" if r == 0 else "(g) Selection", loc="left")
            ax.set_xlim(-0.2, 3.2); ax.margins(y=0.20)

            # (d/h) compute saved
            ax = axes[r, 3]
            for idx, (lbl, c, mk) in enumerate((("Ours", C_OURS, "o"),
                                                ("ES", C_ES, "s"),
                                                ("CDSC", C_CDSC, "^"))):
                ax.plot(x, [s[idx] for s in sv], marker=mk, color=c,
                        markersize=5.5, markeredgecolor="black",
                        markeredgewidth=0.4, label=lbl)
            ax.set_ylabel("Compute saved")
            ax.set_title("(d) Saved" if r == 0 else "(h) Saved", loc="left")
            ax.set_ylim(-0.06, 1.0); ax.set_xlim(-0.2, 3.2)

            for c in range(4):
                axes[r, c].set_xticks(x)
                axes[r, c].set_xticklabels(noise)
                if r == 1:
                    axes[r, c].set_xlabel("Label noise rate")

        fig.tight_layout(rect=[0.035, 0.055, 1.0, 1.0])

        # rotated row labels in the reserved left margin
        for r, (name, _) in enumerate(families):
            bb = axes[r, 0].get_position()
            fig.text(0.012, (bb.y0 + bb.y1) / 2, name, rotation=90,
                     va="center", ha="center", fontweight="bold", fontsize=13)

        # single figure-level legend for the three stopping rules
        handles = [Line2D([0], [0], marker=mk, color=c, markeredgecolor="black",
                          markersize=7, lw=1.8, label=lbl)
                   for lbl, c, mk in (("Ours (calibrated)", C_OURS, "o"),
                                      ("Early stopping", C_ES, "s"),
                                      ("CDSC", C_CDSC, "^"))]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.52, -0.005), fontsize=12)

        fig.savefig(OUT / "fig6_noise_sweep_panels.pdf")
        fig.savefig(OUT / "fig6_noise_sweep_panels.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(); print(f"{f.__name__} -> {OUT}")
