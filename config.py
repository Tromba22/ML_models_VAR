"""
Configuration for VaR Model Comparison Study
=============================================
ML vs Traditional Econometric Models for Value-at-Risk Forecasting
"""

# ── Data Settings ──────────────────────────────────────────────────────────
TICKERS = {
    "SP500": "^GSPC",
    "STOXX600": "^STOXX",
    "DAX": "^GDAXI",
}
START_DATE = "2005-01-01"
END_DATE = "2024-12-31"
# For faster demo runs, set START_DATE = "2012-01-01"
FAST_START_DATE = "2012-01-01"

# ── Rolling Window Settings ────────────────────────────────────────────────
TRAIN_WINDOW = 750           # ~3 years of trading days
REFIT_EVERY = 22             # Re-estimate models every ~1 month (22 trading days)
# For publication: TRAIN_WINDOW = 1000, REFIT_EVERY = 22

# ── VaR Confidence Levels ──────────────────────────────────────────────────
ALPHA_LEVELS = [0.05, 0.01]  # 95% and 99% VaR

# ── GARCH Settings ─────────────────────────────────────────────────────────
GARCH_DIST = "t"             # Student-t for fat tails (use "skewt" for skewed-t)
GARCH_P = 1
GARCH_Q = 1

# ── ML Feature Settings ───────────────────────────────────────────────────
LAG_RETURNS = [1, 2, 3, 5, 10, 22]       # Lagged return days
ROLLING_VOL_WINDOWS = [5, 22, 66]         # Rolling realized vol windows
ROLLING_SKEW_WINDOWS = [22, 66]           # Rolling skewness windows
ROLLING_KURT_WINDOWS = [22, 66]           # Rolling kurtosis windows

# ── Random Forest QR Settings ──────────────────────────────────────────────
# For publication: n_estimators=500, max_depth=10
QRF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": -1,
}

# ── XGBoost QR Settings ───────────────────────────────────────────────────
# For publication: n_estimators=500, max_depth=5
XGB_PARAMS = {
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

# ── Crisis Sub-Period Definitions ──────────────────────────────────────────
REGIMES = {
    "Pre-Crisis":          ("2006-01-01", "2007-06-30"),
    "GFC":                 ("2007-07-01", "2009-06-30"),
    "EU Debt Crisis":      ("2010-01-01", "2012-12-31"),
    "Calm":                ("2013-01-01", "2019-12-31"),
    "COVID":               ("2020-01-01", "2020-12-31"),
    "Post-COVID":          ("2021-01-01", "2024-12-31"),
}

# ── Output Settings ────────────────────────────────────────────────────────
OUTPUT_DIR = "results"
FIGURE_DPI = 150
