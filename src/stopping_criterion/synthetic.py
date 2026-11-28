"""Synthetic loss-curve generator for Phase 0.

Model: per-example 0-1 loss  ell_i(t) ~ Bernoulli(clip(mu(t) + b_i, 0, 1)),
with persistent per-example difficulty b_i ~ N(0, sigma_b^2). The b_i cancel
in the paired difference d_i(t) = ell_i(t) - ell_i(t-1): that is why pairing
is powerful.

Regimes:
  "null"   : mu(t) constant -> Delta_t = 0 every epoch (boundary null, the
             worst case for false alarms). Calibrates the false-alarm rate.
  "change" : mu = base for t < tau, base + step for t >= tau (sudden onset).
             Measures detection power / delay.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class SyntheticConfig:
    n_epochs: int = 150
    n_val: int = 1000
    regime: str = "null"
    base_risk: float = 0.30
    step_size: float = 0.15
    tau: int = 60
    sigma_b: float = 0.10
    start: float = 0.50
    floor: float = 0.20
    decay: float = 20.0
    delta: float = 0.002
    # double descent
    dd_t1: int = 40
    dd_t2: int = 80
    dd_peak: float = 0.35
    dd_floor2: float = 0.10
    # grokking
    grok_t: int = 80
    grok_high: float = 0.50
    grok_low: float = 0.10


def risk_curve(cfg: SyntheticConfig) -> np.ndarray:
    N = cfg.n_epochs
    t = np.arange(N, dtype=float)
    if cfg.regime == "null":
        return np.full(N, cfg.base_risk)
    if cfg.regime == "change":
        mu = np.full(N, cfg.base_risk); mu[cfg.tau:] += cfg.step_size; return mu
    if cfg.regime == "gradual":
        mu = cfg.floor + (cfg.start - cfg.floor) * np.exp(-t / cfg.decay)
        mu_at_tau = cfg.floor + (cfg.start - cfg.floor) * np.exp(-(cfg.tau - 1) / cfg.decay)
        post = t >= cfg.tau
        mu[post] = mu_at_tau + cfg.delta * (t[post] - cfg.tau + 1)
        return mu
    if cfg.regime == "double_descent":
        mu = np.empty(N)
        m1 = t < cfg.dd_t1
        mu[m1] = cfg.start + (cfg.floor - cfg.start) * (t[m1] / cfg.dd_t1)
        m2 = (t >= cfg.dd_t1) & (t < cfg.dd_t2)
        mu[m2] = cfg.floor + (cfg.dd_peak - cfg.floor) * ((t[m2] - cfg.dd_t1) / (cfg.dd_t2 - cfg.dd_t1))
        m3 = t >= cfg.dd_t2
        mu[m3] = cfg.dd_peak + (cfg.dd_floor2 - cfg.dd_peak) * ((t[m3] - cfg.dd_t2) / max(1, N - 1 - cfg.dd_t2))
        return mu
    if cfg.regime == "grokking":
        mu = np.full(N, cfg.grok_high); mu[cfg.grok_t:] = cfg.grok_low; return mu
    raise ValueError(f"unknown regime: {cfg.regime}")

def generate_run(cfg: SyntheticConfig, rng: np.random.Generator):
	mu = risk_curve(cfg)
	b = rng.normal(0.0, cfg.sigma_b, size=cfg.n_val)
	p = np.clip(mu[:, None] + b[None, :], 0.0, 1.0)
	losses = (rng.random((cfg.n_epochs, cfg.n_val)) < p).astype(float)
	val_loss = losses.mean(axis=1)
	return losses, val_loss, mu

def population_risk(cfg: SyntheticConfig, n_mc: int = 200_000, seed: int = 0) -> np.ndarray:
    """Ground-truth R(t) = E_b[clip(mu(t)+b, 0, 1)], b ~ N(0, sigma_b^2).
    Large fixed Monte Carlo sample of b -> stable across runs."""
    mu = risk_curve(cfg)
    b = np.random.default_rng(seed).normal(0.0, cfg.sigma_b, size=n_mc)
    return np.clip(mu[:, None] + b[None, :], 0.0, 1.0).mean(axis=1)
