"""Stopping criteria for Phase 0.

per_epoch_ztest: per-epoch test on the mean paired difference, using a CLT
(normal) approximation. An approximately-exact 'microscope' to reveal the
multiple-testing problem; NOT finite-sample valid. The final method replaces
this with a betting bound. The ONLY difference between naive and corrected is
the per-epoch level: alpha vs alpha/N.

early_stopping: classic patience rule on the scalar validation loss.
"""
from statistics import NormalDist
import numpy as np

_ND = NormalDist()

def per_epoch_ztest(losses: np.ndarray, alpha: float, bonferroni: bool):
	n_epochs, m = losses.shape
	alpha_prime = alpha / n_epochs if bonferroni else alpha
	z_thresh = _ND.inv_cdf(1.0 - alpha_prime)
	d = np.diff(losses, axis=0)
	mean_d = d.mean(axis=1)
	se = d.std(axis=1, ddof=1) / np.sqrt(m)
	se = np.where(se == 0.0, np.inf, se)
	z = mean_d / se
	hist = np.where(z > z_thresh)[0]
	return None if hist.size == 0 else int(hist[0] + 1)
	
def early_stopping(val_loss: np.ndarray, patience: int):
	best, wait = np.inf, 0
	for t, v in enumerate(val_loss):
		if v < best - 1e-12:
			best, wait = v, 0
		else:
			wait += 1
			if wait >= patience:
				return t
	return None
	
def windowed_bonferroni(losses: np.ndarray, alpha: float, window: int):
    """Valid accumulator: test R_t - R_{t-window} > 0 via paired differences
    ell_i(t) - ell_i(t-window) in [-1,1]; Bonferroni over the N-window tests.
    CLT z-test (Phase-0 microscope); betting bound replaces it later."""
    n_epochs, m = losses.shape
    n_tests = n_epochs - window
    z_thresh = _ND.inv_cdf(1.0 - alpha / n_tests)
    D = losses[window:] - losses[:-window]
    mean_D = D.mean(axis=1)
    se = D.std(axis=1, ddof=1) / np.sqrt(m)
    se = np.where(se == 0.0, np.inf, se)
    hits = np.where(mean_D / se > z_thresh)[0]
    return None if hits.size == 0 else int(hits[0] + window)
    
def windowed_bonferroni_grid(losses: np.ndarray, alpha: float, windows):
    """Adaptive accumulator: earliest fire across a grid of windows.
    Bonferroni over all (t, w) tests -> valid under arbitrary dependence."""
    n_epochs, m = losses.shape
    n_tests = sum(n_epochs - w for w in windows)
    z_thresh = _ND.inv_cdf(1.0 - alpha / n_tests)
    best = None
    for w in windows:
        D = losses[w:] - losses[:-w]
        mean_D = D.mean(axis=1)
        se = D.std(axis=1, ddof=1) / np.sqrt(m)
        se = np.where(se == 0.0, np.inf, se)
        hits = np.where(mean_D / se > z_thresh)[0]
        if hits.size:
            t_fire = int(hits[0] + w)
            best = t_fire if best is None else min(best, t_fire)
    return best
    
def betting_evalues_batch(X: np.ndarray, mu0: float = 0.5, lam_max: float = 1.0,
                          return_log: bool = False) -> np.ndarray:
    """One-sided betting e-values for H0: E[x] <= mu0, with x in [0,1].
    X: (k, m); each row an i.i.d. sample. Predictable plug-in bets.
    Returns (k,) e-values, or their natural logs if return_log=True
    (log-space avoids exp overflow for large evidence)."""
    m = X.shape[1]
    cs = np.cumsum(X, axis=1)
    cs2 = np.cumsum(X * X, axis=1)
    idx = np.arange(1, m + 1)
    mean_prev = np.zeros_like(X)
    mean_prev[:, 1:] = cs[:, :-1] / idx[:-1]
    var_prev = np.ones_like(X)
    var_prev[:, 1:] = cs2[:, :-1] / idx[:-1] - (cs[:, :-1] / idx[:-1]) ** 2
    var_prev = np.maximum(var_prev, 1e-6)
    lam = np.clip((mean_prev - mu0) / var_prev, 0.0, lam_max)
    lam[:, 0] = 0.0
    logK = np.sum(np.log1p(lam * (X - mu0)), axis=1)
    return logK if return_log else np.exp(logK)

def windowed_betting_grid(losses: np.ndarray, alpha: float, windows, eps: float = 0.0):
    """Finite-sample-valid accumulator (betting + Bonferroni over a window grid).

    eps = 0.0 : H0 = risk not increasing   (overfitting-onset detection)
    eps > 0.0 : H0 = still improving at rate >= eps per evaluation point
                (improvement-exhaustion / plateau detection).
                For window w:  E[d] <= -eps*w  ->  mu0 = 0.5 - eps*w/2

    Fires at the earliest evaluation point where any window's e-value crosses
    the Bonferroni threshold n_tests/alpha. All comparisons in log-space.
    """
    n_epochs = losses.shape[0]

    valid = []
    for w in windows:
        if not (0 < w < n_epochs):
            continue
        mu0 = 0.5 - eps * w / 2.0
        if 0.0 < mu0 < 1.0:
            valid.append((w, mu0))
    if not valid:
        return None

    n_tests = sum(n_epochs - w for w, _ in valid)
    log_thresh = np.log(n_tests / alpha)

    best = None
    for w, mu0 in valid:
        D = losses[w:] - losses[:-w]              # (N-w, m), in [-1,1]
        X = (D + 1.0) / 2.0                       # rescale to [0,1]
        logK = betting_evalues_batch(X, mu0=mu0, return_log=True)
        hits = np.where(logK >= log_thresh)[0]
        if hits.size:
            t_fire = int(hits[0] + w)
            best = t_fire if best is None else min(best, t_fire)
    return best
    
def max_betting_evalue(losses: np.ndarray, windows) -> float:
    """Largest windowed betting e-value across all (t, w) tests in a run."""
    maxK = 0.0
    for w in windows:
        X = ((losses[w:] - losses[:-w]) + 1.0) / 2.0
        maxK = max(maxK, float(betting_evalues_batch(X, mu0=0.5).max()))
    return maxK


def windowed_betting_threshold(losses: np.ndarray, windows, thresh: float):
    """windowed_betting_grid with an explicit threshold (diagnostic use)."""
    best = None
    for w in windows:
        X = ((losses[w:] - losses[:-w]) + 1.0) / 2.0
        hits = np.where(betting_evalues_batch(X, mu0=0.5) >= thresh)[0]
        if hits.size:
            t_fire = int(hits[0] + w)
            best = t_fire if best is None else min(best, t_fire)
    return best
    
def cdsc(train_loss: np.ndarray, val_loss: np.ndarray, omega: int, mu: float, lam: int):
    """Correlation-Driven Stopping Criterion (base paper baseline).
    Rolling Pearson correlation of the train/val scalar loss curves over a
    window of `omega` epochs; stop once that correlation has been < mu for
    `lam` epochs (counted cumulatively, not necessarily consecutive; lam=0
    means stop at the first below-threshold epoch). Returns stop epoch or None.
    Faithful-in-spirit reconstruction; the exact lambda semantics in the base
    paper are ambiguous, so document this interpretation in the paper."""
    n = len(val_loss)
    count = 0
    need = max(1, int(lam))
    for t in range(omega - 1, n):
        tr = train_loss[t - omega + 1: t + 1]
        va = val_loss[t - omega + 1: t + 1]
        if np.std(tr) < 1e-12 or np.std(va) < 1e-12:
            r = 0.0
        else:
            r = float(np.corrcoef(tr, va)[0, 1])
        if r < mu:
            count += 1
        if count >= need:
            return t
    return None
