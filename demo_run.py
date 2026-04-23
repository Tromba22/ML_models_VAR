"""
Quick Demo Runner — validates the full pipeline on a short dataset.
Run this to verify everything works, then use main.py for full analysis.
"""
import os, sys, warnings, time
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Override config for speed ──────────────────────────────────────────────
import config
config.START_DATE = "2016-01-01"
config.END_DATE = "2024-12-31"
config.TRAIN_WINDOW = 500
config.REFIT_EVERY = 22
config.QRF_PARAMS["n_estimators"] = 50
config.QRF_PARAMS["max_depth"] = 6
config.XGB_PARAMS["n_estimators"] = 80

ALPHA = 0.05

from data_loader import download_data, prepare_dataset
from traditional_models import TRADITIONAL_MODELS, forecast_traditional, var_parametric_normal
from ml_models import ML_MODEL_NAMES, create_ml_model
from backtesting import full_backtest, diebold_mariano_test, compute_violations
from visualization import (
    plot_var_overlay, plot_violation_rates, plot_tick_loss,
    plot_backtest_heatmap, plot_regime_violations,
)

ALL_MODELS = list(TRADITIONAL_MODELS.keys()) + ML_MODEL_NAMES


def run_demo():
    print("=" * 60)
    print("  DEMO: Quick Validation of VaR Pipeline")
    print("=" * 60)

    # ── Data ───────────────────────────────────────────────────────────
    print("\n[1] Loading data...")
    datasets = download_data()
    name = list(datasets.keys())[0]
    df = datasets[name]
    X, y = prepare_dataset(df)
    print(f"    {name}: {len(y)} samples, {X.shape[1]} features")

    # ── Rolling forecast ───────────────────────────────────────────────
    n = len(y)
    start_idx = config.TRAIN_WINDOW
    n_oos = n - start_idx
    refit = 66  # Refit every ~3 months

    forecasts = {m: np.full(n_oos, np.nan) for m in ALL_MODELS}
    dates_oos = y.index[start_idx:]
    returns_oos = y.values[start_idx:]

    ml_cache = {}
    garch_cache = {}

    print(f"\n[2] Rolling VaR forecasting ({n_oos} steps, refit every {refit} days)...")
    t0 = time.time()

    for i in range(n_oos):
        train_end = start_idx + i
        train_start = train_end - config.TRAIN_WINDOW
        ret_window = y.values[train_start:train_end]

        # Traditional models
        for mname in TRADITIONAL_MODELS:
            try:
                if mname in ("GARCH", "EGARCH", "GJR-GARCH", "FHS"):
                    if i % refit == 0 or mname not in garch_cache:
                        var_val, _ = forecast_traditional(mname, ret_window, ALPHA)
                        if var_val is not None and np.isfinite(var_val):
                            var_val = np.clip(var_val, -0.20, 0.0)
                        else:
                            var_val = var_parametric_normal(ret_window, ALPHA)
                        garch_cache[mname] = var_val
                    forecasts[mname][i] = garch_cache[mname]
                else:
                    var_val, _ = forecast_traditional(mname, ret_window, ALPHA)
                    forecasts[mname][i] = var_val
            except Exception:
                forecasts[mname][i] = garch_cache.get(mname, np.nan)

        # ML models
        need_refit = (i % refit == 0)
        X_tr = X.values[train_start:train_end]
        y_tr = y.values[train_start:train_end]
        X_te = X.values[train_end:train_end + 1]

        for ml_name in ML_MODEL_NAMES:
            try:
                if need_refit or ml_name not in ml_cache:
                    model = create_ml_model(ml_name, ALPHA)
                    model.fit(X_tr, y_tr)
                    ml_cache[ml_name] = model
                pred = ml_cache[ml_name].predict_var(X_te)
                forecasts[ml_name][i] = np.clip(pred[0], -0.20, 0.0)
            except Exception:
                forecasts[ml_name][i] = np.nan

        if (i + 1) % 200 == 0 or i == 0:
            elapsed = time.time() - t0
            print(f"    Step {i+1}/{n_oos} ({(i+1)/n_oos*100:.0f}%) | {elapsed:.0f}s")

    print(f"    ✓ Done in {time.time()-t0:.1f}s")

    # ── Backtesting ────────────────────────────────────────────────────
    print(f"\n[3] Backtesting (α={ALPHA})...")
    bt_records = []
    for mname, var_arr in forecasts.items():
        valid = ~np.isnan(var_arr)
        if valid.sum() < 50:
            continue
        bt = full_backtest(returns_oos[valid], var_arr[valid], ALPHA, mname)
        bt_records.append(bt)
        status = "PASS" if not bt["kupiec_reject"] else "FAIL"
        print(f"    {mname:12s} | VR={bt['violation_rate']:.4f} (exp={ALPHA}) | "
              f"Kupiec p={bt['kupiec_pval']:.4f} [{status}] | "
              f"TickLoss={bt['tick_loss']:.6f}")

    bt_df = pd.DataFrame(bt_records)

    # ── Regime backtest ────────────────────────────────────────────────
    print(f"\n[4] Regime breakdown...")
    from config import REGIMES
    regime_records = []
    dates_ts = pd.DatetimeIndex(dates_oos)
    for regime_name, (start, end) in REGIMES.items():
        mask = (dates_ts >= start) & (dates_ts <= end)
        if mask.sum() < 20:
            continue
        print(f"\n    {regime_name} ({mask.sum()} obs):")
        for mname, var_arr in forecasts.items():
            v_sub = var_arr[mask]
            r_sub = returns_oos[mask]
            valid = ~np.isnan(v_sub)
            if valid.sum() < 10:
                continue
            bt = full_backtest(r_sub[valid], v_sub[valid], ALPHA, mname)
            bt["regime"] = regime_name
            regime_records.append(bt)
            print(f"      {mname:12s} | VR={bt['violation_rate']:.4f}")

    regime_df = pd.DataFrame(regime_records)

    # ── Plots ──────────────────────────────────────────────────────────
    print(f"\n[5] Generating plots...")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    generated = []

    f = plot_var_overlay(dates_oos, returns_oos, forecasts, ALPHA, name,
                         models_to_plot=["HistSim", "GARCH", "GJR-GARCH", "QRF", "XGBoost"])
    if f: generated.append(f)
    f = plot_violation_rates(bt_df, ALPHA, name)
    if f: generated.append(f)
    f = plot_tick_loss(bt_df, ALPHA, name)
    if f: generated.append(f)

    if not bt_df.empty:
        # Fake a second alpha row for heatmap (just duplicate with label)
        f = plot_backtest_heatmap(bt_df, name)
        if f: generated.append(f)

    if not regime_df.empty:
        f = plot_regime_violations(regime_df, ALPHA, name)
        if f: generated.append(f)

    # Save CSV
    bt_df.to_csv(f"{config.OUTPUT_DIR}/{name}_backtest_results.csv", index=False)
    generated.append(f"{config.OUTPUT_DIR}/{name}_backtest_results.csv")

    print(f"\n{'=' * 60}")
    print(f"  DEMO COMPLETE — {len(generated)} output files in '{config.OUTPUT_DIR}/'")
    print(f"{'=' * 60}")
    return generated


if __name__ == "__main__":
    files = run_demo()
