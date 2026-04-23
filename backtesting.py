"""
VaR Backtesting Framework
===========================
- Kupiec (1995) Unconditional Coverage (POF) Test
- Christoffersen (1998) Conditional Coverage Test
- Diebold-Mariano (1995) Test for Equal Predictive Accuracy
- Tick / Quantile Loss Function
"""

import numpy as np
import pandas as pd
from scipy import stats


# ═══════════════════════════════════════════════════════════════════════════
# Violation Indicators
# ═══════════════════════════════════════════════════════════════════════════

def compute_violations(returns: np.ndarray, var_forecasts: np.ndarray) -> np.ndarray:
    """Binary hit sequence: 1 if return < VaR (violation), else 0."""
    return (returns < var_forecasts).astype(int)


def violation_rate(returns: np.ndarray, var_forecasts: np.ndarray) -> float:
    """Empirical violation frequency."""
    hits = compute_violations(returns, var_forecasts)
    return hits.mean()


# ═══════════════════════════════════════════════════════════════════════════
# Kupiec (1995) Unconditional Coverage Test (POF)
# ═══════════════════════════════════════════════════════════════════════════

def kupiec_test(returns: np.ndarray, var_forecasts: np.ndarray,
                alpha: float) -> dict:
    """
    Kupiec's Proportion of Failures (POF) test.
    H0: The violation rate equals alpha.
    
    Returns dict with:
        - n_violations: number of violations
        - violation_rate: empirical violation rate
        - lr_stat: likelihood ratio statistic
        - p_value: p-value (chi-sq with 1 df)
        - reject_5pct: whether H0 is rejected at 5% significance
    """
    hits = compute_violations(returns, var_forecasts)
    T = len(hits)
    N = hits.sum()
    p_hat = N / T if T > 0 else 0

    # Handle edge cases
    if N == 0 or N == T:
        return {
            "n_violations": int(N),
            "violation_rate": p_hat,
            "lr_stat": np.nan,
            "p_value": np.nan,
            "reject_5pct": False,
        }

    # Log-likelihood ratio
    lr = 2 * (
        N * np.log(p_hat / alpha)
        + (T - N) * np.log((1 - p_hat) / (1 - alpha))
    )

    p_value = 1 - stats.chi2.cdf(lr, df=1)

    return {
        "n_violations": int(N),
        "violation_rate": round(p_hat, 6),
        "lr_stat": round(lr, 4),
        "p_value": round(p_value, 6),
        "reject_5pct": p_value < 0.05,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Christoffersen (1998) Conditional Coverage Test
# ═══════════════════════════════════════════════════════════════════════════

def christoffersen_test(returns: np.ndarray, var_forecasts: np.ndarray,
                        alpha: float) -> dict:
    """
    Christoffersen's conditional coverage test = UC + Independence.
    Tests both correct coverage AND independence of violations.
    
    Returns dict with:
        - lr_uc: unconditional coverage LR stat
        - lr_ind: independence LR stat
        - lr_cc: conditional coverage LR stat (= lr_uc + lr_ind)
        - p_value_uc, p_value_ind, p_value_cc
        - reject_cc_5pct
    """
    hits = compute_violations(returns, var_forecasts)
    T = len(hits)
    N = hits.sum()
    p_hat = N / T if T > 0 else 0

    # ── Unconditional coverage (same as Kupiec) ────────────────────────
    if N == 0 or N == T:
        return {
            "lr_uc": np.nan, "lr_ind": np.nan, "lr_cc": np.nan,
            "p_value_uc": np.nan, "p_value_ind": np.nan, "p_value_cc": np.nan,
            "reject_cc_5pct": False,
        }

    lr_uc = 2 * (
        N * np.log(p_hat / alpha)
        + (T - N) * np.log((1 - p_hat) / (1 - alpha))
    )
    p_uc = 1 - stats.chi2.cdf(lr_uc, df=1)

    # ── Independence test ──────────────────────────────────────────────
    # Build transition counts: n00, n01, n10, n11
    n00 = n01 = n10 = n11 = 0
    for i in range(1, T):
        prev, curr = hits[i - 1], hits[i]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    # Transition probabilities
    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if (n00 + n01 + n10 + n11) > 0 else 0

    # Avoid log(0)
    eps = 1e-15
    pi01 = np.clip(pi01, eps, 1 - eps)
    pi11 = np.clip(pi11, eps, 1 - eps)
    pi = np.clip(pi, eps, 1 - eps)

    lr_ind = 2 * (
        n00 * np.log(1 - pi01) + n01 * np.log(pi01)
        + n10 * np.log(1 - pi11) + n11 * np.log(pi11)
        - (n00 + n10) * np.log(1 - pi) - (n01 + n11) * np.log(pi)
    )
    # Ensure non-negative (numerical issues)
    lr_ind = max(lr_ind, 0)
    p_ind = 1 - stats.chi2.cdf(lr_ind, df=1)

    # ── Conditional coverage ───────────────────────────────────────────
    lr_cc = lr_uc + lr_ind
    p_cc = 1 - stats.chi2.cdf(lr_cc, df=2)

    return {
        "lr_uc": round(lr_uc, 4),
        "lr_ind": round(lr_ind, 4),
        "lr_cc": round(lr_cc, 4),
        "p_value_uc": round(p_uc, 6),
        "p_value_ind": round(p_ind, 6),
        "p_value_cc": round(p_cc, 6),
        "reject_cc_5pct": p_cc < 0.05,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Quantile (Tick) Loss Function
# ═══════════════════════════════════════════════════════════════════════════

def tick_loss(returns: np.ndarray, var_forecasts: np.ndarray, alpha: float) -> float:
    """
    Quantile / tick / pinball loss — the proper scoring rule for VaR.
    L_alpha(r, q) = (alpha - I(r < q)) * (r - q)
    """
    diff = returns - var_forecasts
    indicator = (diff < 0).astype(float)
    loss = (alpha - indicator) * diff
    return loss.mean()


def tick_loss_series(returns: np.ndarray, var_forecasts: np.ndarray,
                     alpha: float) -> np.ndarray:
    """Per-observation tick loss (for Diebold-Mariano test)."""
    diff = returns - var_forecasts
    indicator = (diff < 0).astype(float)
    return (alpha - indicator) * diff


# ═══════════════════════════════════════════════════════════════════════════
# Diebold-Mariano (1995) Test
# ═══════════════════════════════════════════════════════════════════════════

def diebold_mariano_test(returns: np.ndarray,
                         var_model1: np.ndarray,
                         var_model2: np.ndarray,
                         alpha: float,
                         h: int = 1) -> dict:
    """
    Diebold-Mariano test for equal predictive accuracy.
    Uses tick/quantile loss as the loss function.
    
    H0: E[d_t] = 0  (equal predictive accuracy)
    H1: E[d_t] != 0 (different accuracy)
    
    Parameters:
        h: forecast horizon (1 for 1-day-ahead)
    
    Returns:
        dm_stat, p_value, model1_better (True if model1 has lower loss)
    """
    loss1 = tick_loss_series(returns, var_model1, alpha)
    loss2 = tick_loss_series(returns, var_model2, alpha)
    d = loss1 - loss2
    T = len(d)

    if T < 10:
        return {"dm_stat": np.nan, "p_value": np.nan, "model1_better": None}

    d_bar = d.mean()

    # HAC variance estimator (Newey-West with h-1 lags)
    gamma_0 = np.var(d, ddof=1)
    hac_var = gamma_0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1] if len(d[k:]) > 1 else 0
        hac_var += 2 * (1 - k / h) * gamma_k

    hac_var = max(hac_var, 1e-15)  # prevent division by zero
    dm_stat = d_bar / np.sqrt(hac_var / T)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return {
        "dm_stat": round(dm_stat, 4),
        "p_value": round(p_value, 6),
        "model1_better": d_bar < 0,  # lower loss = better
        "mean_loss_diff": round(d_bar, 8),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Full Backtest Report for a Single Model
# ═══════════════════════════════════════════════════════════════════════════

def full_backtest(returns: np.ndarray, var_forecasts: np.ndarray,
                  alpha: float, model_name: str = "") -> dict:
    """Run all backtests for a model and return a comprehensive report."""
    kup = kupiec_test(returns, var_forecasts, alpha)
    chris = christoffersen_test(returns, var_forecasts, alpha)
    tl = tick_loss(returns, var_forecasts, alpha)
    vr = violation_rate(returns, var_forecasts)

    return {
        "model": model_name,
        "alpha": alpha,
        "n_obs": len(returns),
        "n_violations": kup["n_violations"],
        "violation_rate": vr,
        "expected_rate": alpha,
        "kupiec_lr": kup["lr_stat"],
        "kupiec_pval": kup["p_value"],
        "kupiec_reject": kup["reject_5pct"],
        "chris_lr_cc": chris["lr_cc"],
        "chris_pval_cc": chris["p_value_cc"],
        "chris_pval_ind": chris["p_value_ind"],
        "chris_reject": chris["reject_cc_5pct"],
        "tick_loss": round(tl, 8),
    }
