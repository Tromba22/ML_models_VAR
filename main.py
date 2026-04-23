"""
Main Orchestrator: ML vs Traditional VaR Comparison
=====================================================
Rolling-window out-of-sample VaR forecasting framework.

Usage:
    python main.py
    python main.py --index SP500 --fast     # Single index, fast mode
"""

import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
from itertools import combinations

from config import (
    TICKERS, TRAIN_WINDOW, REFIT_EVERY, ALPHA_LEVELS,
    REGIMES, OUTPUT_DIR,
)
from data_loader import download_data, prepare_dataset
from traditional_models import TRADITIONAL_MODELS, forecast_traditional
from traditional_models import var_parametric_normal as var_parametric_fallback
from ml_models import ML_MODEL_NAMES, create_ml_model
from backtesting import (
    full_backtest, diebold_mariano_test, tick_loss_series,
    compute_violations,
)
from visualization import (
    plot_var_overlay, plot_violation_rates, plot_tick_loss,
    plot_backtest_heatmap, plot_regime_violations, plot_dm_heatmap,
)

warnings.filterwarnings("ignore")

ALL_MODELS = list(TRADITIONAL_MODELS.keys()) + ML_MODEL_NAMES


# ═══════════════════════════════════════════════════════════════════════════
# Rolling Window VaR Forecasting Engine
# ═══════════════════════════════════════════════════════════════════════════

def rolling_var_forecast(df: pd.DataFrame, X_full: pd.DataFrame,
                         y_full: pd.Series, alpha: float,
                         fast_mode: bool = False) -> dict:
    """
    Produce 1-day-ahead VaR forecasts via rolling window for ALL models.
    
    Returns:
        dict of {model_name: np.array of VaR forecasts}
        + dates array, returns array
    """
    n = len(y_full)
    start_idx = TRAIN_WINDOW
    refit = REFIT_EVERY if not fast_mode else REFIT_EVERY * 10

    # Forecast arrays
    n_oos = n - start_idx
    forecasts = {m: np.full(n_oos, np.nan) for m in ALL_MODELS}
    es_forecasts = {m: np.full(n_oos, np.nan) for m in ALL_MODELS}

    dates_oos = y_full.index[start_idx:]
    returns_oos = y_full.values[start_idx:]

    # ML model cache (re-fitted every `refit` steps)
    ml_models_cache = {}
    _garch_cache = {}  # Cache last GARCH VaR for carry-forward

    total_steps = n_oos
    print(f"    Rolling window: {total_steps} out-of-sample forecasts, "
          f"refit every {refit} days")

    t_start = time.time()

    for i in range(n_oos):
        # ── Training window indices ────────────────────────────────────
        train_end = start_idx + i           # exclusive
        train_start = train_end - TRAIN_WINDOW

        # ── 1. Traditional models ──────────────────────────────────────
        returns_window = y_full.values[train_start:train_end]

        for model_name in TRADITIONAL_MODELS:
            try:
                if model_name in ("GARCH", "EGARCH", "GJR-GARCH", "FHS"):
                    # Refit GARCH models every `refit` steps (expensive)
                    if i % refit == 0 or np.isnan(forecasts[model_name][max(0, i - 1)]):
                        var_val, es_val = forecast_traditional(model_name, returns_window, alpha)
                        # Sanity clip: VaR should be negative and bounded
                        if var_val is not None and np.isfinite(var_val):
                            var_val = np.clip(var_val, -0.20, 0.0)
                        else:
                            var_val = var_parametric_fallback(returns_window, alpha)
                        forecasts[model_name][i] = var_val
                        es_forecasts[model_name][i] = es_val if (es_val is not None and np.isfinite(es_val)) else np.nan
                        # Cache for carry-forward
                        _garch_cache[model_name] = var_val
                    else:
                        forecasts[model_name][i] = _garch_cache.get(model_name, np.nan)
                else:
                    # HistSim and Parametric are cheap — compute every step
                    var_val, es_val = forecast_traditional(model_name, returns_window, alpha)
                    forecasts[model_name][i] = var_val
            except Exception:
                forecasts[model_name][i] = _garch_cache.get(model_name, np.nan)

        # ── 2. ML models (refit every `refit` steps) ──────────────────
        need_refit = (i % refit == 0)
        X_train = X_full.values[train_start:train_end]
        y_train = y_full.values[train_start:train_end]
        X_test = X_full.values[train_end:train_end + 1]

        for ml_name in ML_MODEL_NAMES:
            try:
                if need_refit or ml_name not in ml_models_cache:
                    model = create_ml_model(ml_name, alpha)
                    model.fit(X_train, y_train)
                    ml_models_cache[ml_name] = model

                cached = ml_models_cache[ml_name]
                var_pred = cached.predict_var(X_test)
                # Clip: VaR must be negative and bounded
                var_pred = np.clip(var_pred, -0.20, 0.0)
                forecasts[ml_name][i] = var_pred[0]

                es_pred = cached.predict_es(X_test)
                if es_pred is not None:
                    es_forecasts[ml_name][i] = es_pred[0]
            except Exception:
                forecasts[ml_name][i] = np.nan

        # Progress
        if (i + 1) % 500 == 0 or i == 0:
            elapsed = time.time() - t_start
            pct = (i + 1) / total_steps * 100
            eta = elapsed / (i + 1) * (total_steps - i - 1)
            print(f"      [{pct:5.1f}%] Step {i+1}/{total_steps} | "
                  f"Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s")

    elapsed = time.time() - t_start
    print(f"    ✓ Forecasting complete in {elapsed:.1f}s")

    return {
        "forecasts": forecasts,
        "es_forecasts": es_forecasts,
        "dates": dates_oos,
        "returns": returns_oos,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Regime-Level Backtesting
# ═══════════════════════════════════════════════════════════════════════════

def regime_backtest(dates, returns, forecasts, alpha):
    """Run backtests within each crisis sub-period."""
    records = []
    dates_ts = pd.DatetimeIndex(dates)

    for regime_name, (start, end) in REGIMES.items():
        mask = (dates_ts >= start) & (dates_ts <= end)
        if mask.sum() < 30:
            continue
        r_sub = returns[mask]
        for model_name, var_arr in forecasts.items():
            v_sub = var_arr[mask]
            valid = ~np.isnan(v_sub)
            if valid.sum() < 20:
                continue
            r_v = r_sub[valid]
            v_v = v_sub[valid]
            bt = full_backtest(r_v, v_v, alpha, model_name)
            bt["regime"] = regime_name
            records.append(bt)

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════

def run_analysis(index_name: str, df: pd.DataFrame, fast_mode: bool = False):
    """Full analysis pipeline for a single index."""
    print(f"\n{'═' * 60}")
    print(f"  ANALYSIS: {index_name}")
    print(f"{'═' * 60}")

    # ── Prepare data ───────────────────────────────────────────────────
    print("\n  [1/5] Preparing features...")
    X, y = prepare_dataset(df)
    print(f"    {X.shape[1]} features, {len(y)} samples")

    all_backtest_results = []
    all_regime_results = []
    all_dm_results = []
    all_var_data = {}

    for alpha in ALPHA_LEVELS:
        conf = int((1 - alpha) * 100)
        print(f"\n  [2/5] Rolling VaR Forecasting — {conf}% confidence (α={alpha})...")

        # ── Rolling forecast ───────────────────────────────────────────
        result = rolling_var_forecast(df, X, y, alpha, fast_mode=fast_mode)
        forecasts = result["forecasts"]
        dates = result["dates"]
        returns = result["returns"]

        all_var_data[alpha] = result

        # ── Backtesting ────────────────────────────────────────────────
        print(f"\n  [3/5] Backtesting ({conf}% VaR)...")
        for model_name, var_arr in forecasts.items():
            valid = ~np.isnan(var_arr)
            if valid.sum() < 50:
                print(f"    ⚠ {model_name}: insufficient forecasts ({valid.sum()}), skipping")
                continue
            bt = full_backtest(returns[valid], var_arr[valid], alpha, model_name)
            all_backtest_results.append(bt)

            status = "✓ PASS" if not bt["kupiec_reject"] else "✗ FAIL"
            print(f"    {model_name:12s} | VR={bt['violation_rate']:.4f} | "
                  f"Kupiec p={bt['kupiec_pval']:.4f} [{status}] | "
                  f"Tick={bt['tick_loss']:.6f}")

        # ── Regime backtests ───────────────────────────────────────────
        print(f"\n  [4/5] Regime-specific backtests ({conf}%)...")
        regime_df = regime_backtest(dates, returns, forecasts, alpha)
        all_regime_results.append(regime_df)

        # ── Diebold-Mariano tests ──────────────────────────────────────
        print(f"\n  [5/5] Diebold-Mariano tests ({conf}%)...")
        model_names_valid = [m for m in ALL_MODELS
                             if not np.all(np.isnan(forecasts[m]))]
        for m1, m2 in combinations(model_names_valid, 2):
            valid = ~(np.isnan(forecasts[m1]) | np.isnan(forecasts[m2]))
            if valid.sum() < 50:
                continue
            dm = diebold_mariano_test(
                returns[valid], forecasts[m1][valid], forecasts[m2][valid], alpha
            )
            dm["model1"] = m1
            dm["model2"] = m2
            dm["alpha"] = alpha
            dm["index"] = index_name
            all_dm_results.append(dm)

            sig = "***" if dm["p_value"] < 0.01 else ("**" if dm["p_value"] < 0.05 else "")
            better = m1 if dm.get("model1_better") else m2
            print(f"    {m1:12s} vs {m2:12s} | DM={dm['dm_stat']:+7.3f} "
                  f"p={dm['p_value']:.4f} {sig:3s} | Better: {better}")

    # ── Compile results ────────────────────────────────────────────────
    bt_df = pd.DataFrame(all_backtest_results)
    regime_df = pd.concat(all_regime_results, ignore_index=True) if all_regime_results else pd.DataFrame()
    dm_df = pd.DataFrame(all_dm_results)

    # ── Generate plots ─────────────────────────────────────────────────
    print(f"\n  Generating plots...")
    generated_files = []
    for alpha in ALPHA_LEVELS:
        if alpha in all_var_data:
            data = all_var_data[alpha]
            f = plot_var_overlay(data["dates"], data["returns"],
                            data["forecasts"], alpha, index_name)
            if f: generated_files.append(f)

    if not bt_df.empty:
        for alpha in ALPHA_LEVELS:
            f = plot_violation_rates(bt_df, alpha, index_name)
            if f: generated_files.append(f)
            f = plot_tick_loss(bt_df, alpha, index_name)
            if f: generated_files.append(f)
        f = plot_backtest_heatmap(bt_df, index_name)
        if f: generated_files.append(f)

    if not regime_df.empty:
        for alpha in ALPHA_LEVELS:
            f = plot_regime_violations(regime_df, alpha, index_name)
            if f: generated_files.append(f)

    if not dm_df.empty:
        for alpha in ALPHA_LEVELS:
            f = plot_dm_heatmap(dm_df, alpha, index_name)
            if f: generated_files.append(f)

    # ── Save tables ────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bt_df.to_csv(f"{OUTPUT_DIR}/{index_name}_backtest_results.csv", index=False)
    if not regime_df.empty:
        regime_df.to_csv(f"{OUTPUT_DIR}/{index_name}_regime_results.csv", index=False)
    if not dm_df.empty:
        dm_df.to_csv(f"{OUTPUT_DIR}/{index_name}_dm_results.csv", index=False)
    generated_files.append(f"{OUTPUT_DIR}/{index_name}_backtest_results.csv")

    print(f"\n  ✓ {index_name} analysis complete. Results in {OUTPUT_DIR}/")
    return bt_df, regime_df, dm_df, generated_files


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="ML vs Traditional VaR Comparison")
    parser.add_argument("--index", type=str, default=None,
                        help="Single index to analyze (SP500, STOXX600, DAX)")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode: less frequent refitting")
    parser.add_argument("--demo", action="store_true",
                        help="Demo mode: shorter data, single alpha, quick validation")
    args = parser.parse_args()

    # In demo mode, override settings for speed
    if args.demo:
        args.fast = True
        import config
        config.START_DATE = "2018-01-01"
        config.FAST_START_DATE = "2018-01-01"
        config.ALPHA_LEVELS = [0.05]  # Only 95% VaR
        config.TRAIN_WINDOW = 500
        global ALPHA_LEVELS
        ALPHA_LEVELS = [0.05]

    print("=" * 60)
    print("  ML vs TRADITIONAL ECONOMETRIC VaR COMPARISON")
    print("  Rolling-Window Out-of-Sample Forecasting Framework")
    print("=" * 60)

    # Download data
    print("\n[0] Downloading data...")
    datasets = download_data()

    if args.index:
        if args.index not in datasets:
            print(f"Error: {args.index} not found. Available: {list(datasets.keys())}")
            return
        datasets = {args.index: datasets[args.index]}

    # Run analysis per index
    all_bt = []
    all_generated = []
    for name, df in datasets.items():
        bt_df, regime_df, dm_df, gen_files = run_analysis(name, df, fast_mode=args.fast)
        all_bt.append(bt_df)
        all_generated.extend(gen_files)

    # Summary
    if all_bt:
        combined = pd.concat(all_bt, ignore_index=True)
        combined.to_csv(f"{OUTPUT_DIR}/combined_backtest_results.csv", index=False)
        print(f"\n{'═' * 60}")
        print("  SUMMARY OF ALL RESULTS")
        print(f"{'═' * 60}")
        summary_cols = ["model", "alpha", "violation_rate", "kupiec_pval",
                        "chris_pval_cc", "tick_loss", "kupiec_reject", "chris_reject"]
        available = [c for c in summary_cols if c in combined.columns]
        print(combined[available].to_string(index=False))

    print(f"\n✓ All analyses complete. Output files in '{OUTPUT_DIR}/'")
    return all_generated


if __name__ == "__main__":
    all_files = main()
