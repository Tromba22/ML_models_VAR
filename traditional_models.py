"""
Traditional VaR Models
=======================
(i)   Historical Simulation
(ii)  Parametric (Variance-Covariance / Normal)
(iii) GARCH(1,1)
(iv)  EGARCH(1,1)
(v)   GJR-GARCH(1,1)
(vi)  Filtered Historical Simulation (GARCH + empirical residuals)

All models produce 1-day-ahead VaR forecasts at given alpha levels.
"""

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from arch import arch_model
from config import GARCH_DIST, GARCH_P, GARCH_Q, TRAIN_WINDOW

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ═══════════════════════════════════════════════════════════════════════════
# (i) Historical Simulation VaR
# ═══════════════════════════════════════════════════════════════════════════

def var_historical_simulation(returns: np.ndarray, alpha: float) -> float:
    """VaR as the empirical quantile of the rolling window."""
    return np.percentile(returns, alpha * 100)


# ═══════════════════════════════════════════════════════════════════════════
# (ii) Parametric (Variance-Covariance) VaR – Normal
# ═══════════════════════════════════════════════════════════════════════════

def var_parametric_normal(returns: np.ndarray, alpha: float) -> float:
    """VaR under normality: mu + sigma * z_alpha."""
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    return mu + sigma * stats.norm.ppf(alpha)


# ═══════════════════════════════════════════════════════════════════════════
# (iii–v) GARCH Family VaR
# ═══════════════════════════════════════════════════════════════════════════

def _fit_garch(returns_pct: np.ndarray, vol_model: str = "GARCH",
               dist: str = GARCH_DIST, p: int = GARCH_P, q: int = GARCH_Q):
    """
    Fit a GARCH-family model using the `arch` library.
    vol_model: 'GARCH', 'EGARCH', or 'GJRGARCH'
    Returns (fitted result, scale_factor) or (None, 1).
    """
    try:
        am = arch_model(
            returns_pct,
            mean="Constant",
            vol=vol_model,
            p=p, q=q,
            dist=dist,
            rescale=True,  # Let arch handle rescaling for numerical stability
        )
        res = am.fit(disp="off", show_warning=False)
        scale = res.scale if hasattr(res, 'scale') else 1.0
        return res, scale
    except Exception:
        return None, 1.0


def var_garch_family(returns: np.ndarray, alpha: float,
                     vol_model: str = "GARCH") -> tuple[float, float | None]:
    """
    1-day-ahead VaR from a GARCH-family model.
    returns: log returns (not percentage).
    Returns (VaR, ES) — ES may be None if unavailable.
    """
    returns_pct = returns * 100  # Work in percentage scale
    res, scale = _fit_garch(returns_pct, vol_model=vol_model)
    if res is None:
        return var_parametric_normal(returns, alpha), None

    # Forecast 1-step-ahead conditional variance
    fcast = res.forecast(horizon=1)
    mu = fcast.mean.iloc[-1, 0] / scale      # Undo rescaling
    sigma = np.sqrt(fcast.variance.iloc[-1, 0]) / scale

    # Get quantile from fitted distribution
    params = res.params

    if "nu" in params.index and "lambda" in params.index:
        nu = params["nu"]
        lam = params["lambda"]
        q = stats.nct.ppf(alpha, df=max(nu, 2.1), nc=lam)
    elif "nu" in params.index:
        nu = params["nu"]
        q = stats.t.ppf(alpha, df=max(nu, 2.1))
    else:
        q = stats.norm.ppf(alpha)

    var_pct = mu + sigma * q
    var_ret = var_pct / 100  # Convert back to return scale
    # Sanity clip: VaR should be negative and reasonably bounded
    var_ret = np.clip(var_ret, -0.20, 0.05)

    # Simple ES estimate
    es = None
    try:
        std_resid = res.std_resid
        std_resid = std_resid[np.isfinite(std_resid)]
        threshold = np.percentile(std_resid, alpha * 100)
        tail = std_resid[std_resid <= threshold]
        if len(tail) > 0:
            es_std = tail.mean()
            es = (mu + sigma * es_std) / 100
            es = np.clip(es, -0.25, 0.0)
    except Exception:
        pass

    return var_ret, es


# ═══════════════════════════════════════════════════════════════════════════
# (vi) Filtered Historical Simulation
# ═══════════════════════════════════════════════════════════════════════════

def var_filtered_historical_simulation(returns: np.ndarray, alpha: float) -> tuple[float, float | None]:
    """
    FHS: Fit GARCH(1,1), extract standardized residuals,
    then use the empirical distribution of residuals * forecast sigma for VaR.
    """
    returns_pct = returns * 100
    res, scale = _fit_garch(returns_pct, vol_model="GARCH")
    if res is None:
        return var_parametric_normal(returns, alpha), None

    # 1-step-ahead forecast (undo rescaling)
    fcast = res.forecast(horizon=1)
    mu = fcast.mean.iloc[-1, 0] / scale
    sigma = np.sqrt(fcast.variance.iloc[-1, 0]) / scale

    # Standardized residuals
    std_resid = res.std_resid
    std_resid = std_resid[np.isfinite(std_resid)]

    # Empirical quantile of standardized residuals
    q = np.percentile(std_resid, alpha * 100)
    var_pct = mu + sigma * q
    var_ret = var_pct / 100
    var_ret = np.clip(var_ret, -0.20, 0.05)

    # ES from FHS
    tail = std_resid[std_resid <= q]
    es = None
    if len(tail) > 0:
        es = (mu + sigma * tail.mean()) / 100

    return var_ret, es


# ═══════════════════════════════════════════════════════════════════════════
# Unified Interface
# ═══════════════════════════════════════════════════════════════════════════

TRADITIONAL_MODELS = {
    "HistSim":    lambda r, a: (var_historical_simulation(r, a), None),
    "Parametric": lambda r, a: (var_parametric_normal(r, a), None),
    "GARCH":      lambda r, a: var_garch_family(r, a, "GARCH"),
    "EGARCH":     lambda r, a: var_garch_family(r, a, "EGARCH"),
    "GJR-GARCH":  lambda r, a: var_garch_family(r, a, "GJRGARCH"),
    "FHS":        lambda r, a: var_filtered_historical_simulation(r, a),
}


def forecast_traditional(model_name: str, returns: np.ndarray, alpha: float) -> tuple[float, float | None]:
    """Compute 1-day-ahead VaR (and ES if available) from a traditional model."""
    func = TRADITIONAL_MODELS[model_name]
    result = func(returns, alpha)
    return result
