"""
Data Loader & Feature Engineering
==================================
Downloads equity index data and constructs ML features for VaR estimation.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from config import (
    TICKERS, START_DATE, END_DATE,
    LAG_RETURNS, ROLLING_VOL_WINDOWS, ROLLING_SKEW_WINDOWS, ROLLING_KURT_WINDOWS,
)


def _generate_synthetic_index(name: str, seed: int) -> pd.DataFrame:
    """
    Generate synthetic daily returns mimicking an equity index with:
    - GARCH(1,1) volatility clustering
    - Skewed-t innovations (fat tails)
    - Regime shifts at GFC and COVID periods
    Use this when Yahoo Finance is unavailable; replace with real data for publication.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START_DATE, END_DATE)
    T = len(dates)

    # GARCH(1,1) parameters
    omega = 1e-6
    alpha_g = 0.09
    beta_g = 0.89
    mu = 0.0003

    # Regime multipliers (higher vol in crisis)
    vol_mult = np.ones(T)
    for i, d in enumerate(dates):
        if pd.Timestamp("2008-09-01") <= d <= pd.Timestamp("2009-03-31"):
            vol_mult[i] = 3.5   # GFC peak
        elif pd.Timestamp("2007-07-01") <= d <= pd.Timestamp("2009-06-30"):
            vol_mult[i] = 2.2   # GFC broader
        elif pd.Timestamp("2010-05-01") <= d <= pd.Timestamp("2012-06-30"):
            vol_mult[i] = 1.5   # EU debt
        elif pd.Timestamp("2020-02-20") <= d <= pd.Timestamp("2020-04-30"):
            vol_mult[i] = 4.0   # COVID crash
        elif pd.Timestamp("2020-05-01") <= d <= pd.Timestamp("2020-12-31"):
            vol_mult[i] = 1.8   # COVID recovery

    # Simulate GARCH returns
    returns = np.zeros(T)
    sigma2 = np.zeros(T)
    sigma2[0] = omega / (1 - alpha_g - beta_g)

    for t in range(T):
        # Skewed-t innovations (df=5 gives fat tails)
        z = rng.standard_t(df=5) * 1.0
        # Slight negative skew
        if rng.random() < 0.55:
            z = -abs(z) if z > 0 else z

        sigma2_adj = sigma2[t] * vol_mult[t]
        returns[t] = mu + np.sqrt(sigma2_adj) * z
        # Cap extreme returns to +/- 15% daily (realistic bound)
        returns[t] = np.clip(returns[t], -0.15, 0.15)

        if t < T - 1:
            sigma2[t + 1] = omega + alpha_g * (returns[t] - mu) ** 2 + beta_g * sigma2[t]

    # Build price series
    prices = 100 * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        "Close": prices,
        "log_return": returns,
    }, index=dates)
    return df


def download_data() -> dict[str, pd.DataFrame]:
    """Download adjusted close prices and compute log returns.
    Falls back to synthetic data if Yahoo Finance is unavailable."""
    datasets = {}
    use_synthetic = False

    for name, ticker in TICKERS.items():
        print(f"  Downloading {name} ({ticker})...")
        try:
            df = yf.download(ticker, start=START_DATE, end=END_DATE,
                             auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty or len(df) < 500:
                raise ValueError("Insufficient data")
            df = df[["Close"]].dropna()
            df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
            df = df.dropna()
            datasets[name] = df
            print(f"    ✓ {len(df)} observations ({df.index[0].date()} → {df.index[-1].date()})")
        except Exception as e:
            use_synthetic = True
            print(f"    ⚠ Download failed ({e}), will use synthetic data.")

    if use_synthetic or len(datasets) == 0:
        print("\n  ⚠ Using SYNTHETIC data (GARCH-simulated with regime shifts).")
        print("    Replace with real data (yfinance/Bloomberg) for publication.\n")
        seeds = {"SP500": 42, "STOXX600": 123, "DAX": 456}
        datasets = {}
        for name, seed in seeds.items():
            df = _generate_synthetic_index(name, seed)
            datasets[name] = df
            print(f"    ✓ {name}: {len(df)} synthetic observations "
                  f"({df.index[0].date()} → {df.index[-1].date()})")

    return datasets


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct feature matrix for ML models.
    Features: lagged returns, rolling vol, rolling skew/kurt, 
    asymmetric indicators, lagged VaR violations proxy.
    """
    r = df["log_return"].copy()
    feat = pd.DataFrame(index=df.index)

    # ── Lagged returns ─────────────────────────────────────────────────
    for lag in LAG_RETURNS:
        feat[f"ret_lag{lag}"] = r.shift(lag)

    # ── Lagged absolute / squared returns ──────────────────────────────
    for lag in [1, 2, 5]:
        feat[f"abs_ret_lag{lag}"] = r.abs().shift(lag)
        feat[f"sq_ret_lag{lag}"] = (r ** 2).shift(lag)

    # ── Rolling realized volatility ────────────────────────────────────
    for w in ROLLING_VOL_WINDOWS:
        feat[f"rvol_{w}d"] = r.rolling(w).std().shift(1)

    # ── Rolling skewness / kurtosis ────────────────────────────────────
    for w in ROLLING_SKEW_WINDOWS:
        feat[f"skew_{w}d"] = r.rolling(w).skew().shift(1)
    for w in ROLLING_KURT_WINDOWS:
        feat[f"kurt_{w}d"] = r.rolling(w).kurt().shift(1)

    # ── Asymmetric return indicator (negative return dummy) ────────────
    feat["neg_ret_lag1"] = (r.shift(1) < 0).astype(float)
    feat["neg_ret_x_abs"] = feat["neg_ret_lag1"] * r.abs().shift(1)

    # ── Rolling min/max return (tail indicators) ───────────────────────
    feat["min_ret_22d"] = r.rolling(22).min().shift(1)
    feat["max_ret_22d"] = r.rolling(22).max().shift(1)

    # ── Rolling cumulative return (momentum) ───────────────────────────
    feat["cum_ret_5d"] = r.rolling(5).sum().shift(1)
    feat["cum_ret_22d"] = r.rolling(22).sum().shift(1)

    return feat


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build features and align with target (log_return). Drop NaN rows."""
    features = build_features(df)
    target = df["log_return"]
    combined = features.join(target, how="inner").dropna()
    X = combined.drop(columns=["log_return"])
    y = combined["log_return"]
    return X, y


if __name__ == "__main__":
    print("=" * 60)
    print("Data Download & Feature Engineering")
    print("=" * 60)
    datasets = download_data()
    for name, df in datasets.items():
        X, y = prepare_dataset(df)
        print(f"\n{name}: {X.shape[1]} features, {len(y)} samples")
        print(f"  Features: {list(X.columns[:8])} ...")
