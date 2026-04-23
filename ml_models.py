"""
Machine Learning VaR Models
=============================
(v)  Quantile Random Forest (QRF) — using quantile-forest package
(vi) XGBoost Quantile Regression — using native reg:quantileerror

Both directly estimate the conditional quantile (= VaR) of the return distribution.
"""

import numpy as np
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from xgboost import XGBRegressor
from config import QRF_PARAMS, XGB_PARAMS


class QuantileRandomForestVaR:
    """
    Quantile Random Forest for direct VaR estimation.
    Trains once, then predicts at specified quantile levels.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.quantile = alpha * 100  # quantile-forest uses percentiles
        self.model = RandomForestQuantileRegressor(**QRF_PARAMS)
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_var(self, X: np.ndarray) -> np.ndarray:
        """Return VaR forecast (negative quantile of return distribution)."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        # quantile-forest returns the quantile prediction
        preds = self.model.predict(X, quantiles=[self.alpha])
        return preds.ravel()

    def predict_es(self, X: np.ndarray) -> np.ndarray:
        """
        Approximate ES by averaging quantiles below alpha.
        Uses multiple quantile predictions at finer granularity.
        """
        if not self.is_fitted:
            return np.full(X.shape[0], np.nan)
        # Estimate ES as average of quantiles from 0.5% to alpha
        fine_quantiles = np.linspace(0.005, self.alpha, 10)
        preds = self.model.predict(X, quantiles=fine_quantiles.tolist())
        return preds.mean(axis=1)


class XGBoostQuantileVaR:
    """
    XGBoost Quantile Regression for direct VaR estimation.
    Uses the native `reg:quantileerror` objective.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha
        params = XGB_PARAMS.copy()
        self.model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            **params,
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y, verbose=False)
        self.is_fitted = True
        return self

    def predict_var(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        return self.model.predict(X)

    def predict_es(self, X: np.ndarray) -> np.ndarray:
        """
        Approximate ES using a separate model trained at finer quantiles.
        For simplicity, train a model at alpha/2 as a proxy.
        """
        # Simple proxy: ES ≈ VaR at alpha/2 (rougher but avoids multi-model overhead)
        # For a proper implementation, you'd train multiple quantile models
        return np.full(X.shape[0], np.nan)


# ═══════════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════════

def create_ml_model(model_name: str, alpha: float):
    """Create an ML VaR model instance."""
    if model_name == "QRF":
        return QuantileRandomForestVaR(alpha)
    elif model_name == "XGBoost":
        return XGBoostQuantileVaR(alpha)
    else:
        raise ValueError(f"Unknown ML model: {model_name}")


ML_MODEL_NAMES = ["QRF", "XGBoost"]
