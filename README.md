# ML vs Traditional Econometric VaR Comparison

## Research Question
Do ML models (Random Forest, XGBoost) provide more accurate VaR forecasts than traditional econometric models (Historical Simulation, Parametric, GARCH, EGARCH, GJR-GARCH)?

## Project Structure

```
var_project/
├── config.py              # All parameters (windows, alphas, model hyperparams, regimes)
├── data_loader.py         # Yahoo Finance download + feature engineering (25 ML features)
├── traditional_models.py  # HistSim, Parametric, GARCH(1,1), EGARCH, GJR-GARCH, FHS
├── ml_models.py           # Quantile Random Forest, XGBoost Quantile Regression
├── backtesting.py         # Kupiec (1995), Christoffersen (1998), Diebold-Mariano (1995)
├── visualization.py       # Publication-quality plots (overlay, heatmaps, regime bars)
├── main.py                # Full analysis pipeline (all indices, both alphas)
├── demo_run.py            # Quick validation run (~70 seconds)
├── requirements.txt       # Python dependencies
└── results/               # Output CSVs and PNGs
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Quick demo (~70s, synthetic data, single index, 95% VaR only)
python demo_run.py

# 3. Full analysis (all 3 indices, 95% + 99% VaR) — ~30 min on a modern laptop
python main.py

# 4. Single index, faster
python main.py --index SP500 --fast
```

## Before Publication: Switch to Real Data

The code auto-downloads from Yahoo Finance. If blocked (proxy/firewall), it falls
back to synthetic GARCH-simulated data. On your local machine, yfinance should work
out of the box. For Bloomberg data, replace `download_data()` in `data_loader.py`.

**Tickers:**
- S&P 500: `^GSPC`
- STOXX Europe 600: `^STOXX` (or use `STOXX` ETF if unavailable)
- DAX: `^GDAXI`

## Key Configuration (config.py)

| Parameter | Demo | Publication |
|-----------|------|-------------|
| TRAIN_WINDOW | 500 | 1000 |
| REFIT_EVERY | 66 | 22 |
| QRF n_estimators | 50 | 500 |
| XGB n_estimators | 80 | 500 |
| GARCH_DIST | "t" | "skewt" |
| ALPHA_LEVELS | [0.05] | [0.05, 0.01] |

## Methodology

### Traditional Models
- **Historical Simulation**: Empirical quantile of rolling window
- **Parametric (Normal)**: μ + σ × z_α (variance-covariance)
- **GARCH(1,1)**: Conditional variance with Student-t innovations
- **EGARCH(1,1)**: Asymmetric volatility (leverage effect)
- **GJR-GARCH(1,1)**: Threshold asymmetry
- **FHS**: GARCH volatility + empirical residual distribution

### ML Models
- **Quantile Random Forest (QRF)**: Direct conditional quantile estimation
  via `quantile-forest` package — 25 features including lagged returns,
  rolling vol/skew/kurt, asymmetric indicators
- **XGBoost Quantile Regression**: Uses `reg:quantileerror` objective
  for direct VaR estimation at specified α levels

### Backtesting
- **Kupiec (1995)**: Unconditional coverage — violation rate = α?
- **Christoffersen (1998)**: Conditional coverage — violations independent?
- **Diebold-Mariano (1995)**: Pairwise forecast accuracy (tick/quantile loss)
- **Tick (Pinball) Loss**: Proper scoring rule for quantile forecasts

### Features for ML Models (25 total)
- Lagged returns: 1, 2, 3, 5, 10, 22 days
- Lagged absolute & squared returns: 1, 2, 5 days
- Rolling realized volatility: 5, 22, 66 days
- Rolling skewness: 22, 66 days
- Rolling kurtosis: 22, 66 days
- Negative return indicator and interaction
- Rolling min/max return (22d)
- Cumulative return (5d, 22d momentum)

## Demo Results (Synthetic Data, 95% VaR)

| Model | Violation Rate | Expected | Kupiec p | Status | Tick Loss |
|-------|---------------|----------|----------|--------|-----------|
| GARCH | 0.054 | 0.05 | 0.397 | ✓ PASS | 0.00636 |
| EGARCH | 0.060 | 0.05 | 0.074 | ✓ PASS | 0.00630 |
| **QRF** | **0.047** | **0.05** | **0.576** | **✓ PASS** | **0.00544** |
| HistSim | 0.038 | 0.05 | 0.012 | ✗ FAIL | 0.00660 |
| XGBoost | 0.085 | 0.05 | 0.000 | ✗ FAIL | 0.00566 |

**Key finding**: QRF passes Kupiec with the lowest tick loss. During COVID,
GARCH/EGARCH/QRF maintain ~5% violation rates while Parametric hits 28.6%.
