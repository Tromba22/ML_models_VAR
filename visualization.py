"""
Visualization Module
=====================
Publication-quality figures for the VaR comparison study.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from config import REGIMES, FIGURE_DPI, OUTPUT_DIR
import os

# ── Style ──────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {
    "HistSim":    "#636EFA",
    "Parametric": "#EF553B",
    "GARCH":      "#00CC96",
    "EGARCH":     "#AB63FA",
    "GJR-GARCH":  "#FFA15A",
    "FHS":        "#19D3F3",
    "QRF":        "#FF6692",
    "XGBoost":    "#B6E880",
}


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Returns + VaR Overlay Plot
# ═══════════════════════════════════════════════════════════════════════════

def plot_var_overlay(dates, returns, var_dict, alpha, index_name,
                     models_to_plot=None, figsize=(16, 6)):
    """
    Plot returns with VaR forecasts overlaid.
    var_dict: {model_name: var_array}
    """
    ensure_output_dir()
    if models_to_plot is None:
        models_to_plot = list(var_dict.keys())

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(dates, returns, color="gray", alpha=0.4, width=1, label="Returns")

    for model in models_to_plot:
        if model in var_dict:
            ax.plot(dates, var_dict[model], color=COLORS.get(model, "black"),
                    linewidth=0.8, label=f"{model} VaR", alpha=0.85)

    # Shade crisis periods
    for regime_name, (start, end) in REGIMES.items():
        if regime_name in ("GFC", "COVID"):
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                       alpha=0.10, color="red", zorder=0)

    ax.set_title(f"{index_name} — {int((1-alpha)*100)}% VaR Forecasts", fontsize=14, fontweight="bold")
    ax.set_ylabel("Log Return")
    ax.legend(loc="lower left", fontsize=8, ncol=4)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()

    fname = f"{OUTPUT_DIR}/{index_name}_var_overlay_{int((1-alpha)*100)}.png"
    fig.savefig(fname, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")
    return fname


# ═══════════════════════════════════════════════════════════════════════════
# 2. Violation Rate Comparison (Bar Chart)
# ═══════════════════════════════════════════════════════════════════════════

def plot_violation_rates(backtest_results: pd.DataFrame, alpha: float,
                         index_name: str, figsize=(10, 5)):
    """Bar chart of violation rates with expected rate line."""
    ensure_output_dir()
    df = backtest_results[backtest_results["alpha"] == alpha].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=figsize)
    models = df["model"].values
    rates = df["violation_rate"].values
    colors = [COLORS.get(m, "gray") for m in models]

    bars = ax.bar(models, rates, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(alpha, color="red", linestyle="--", linewidth=1.5, label=f"Expected ({alpha})")

    # Add value labels
    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_title(f"{index_name} — Violation Rates ({int((1-alpha)*100)}% VaR)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Violation Rate")
    ax.legend()
    ax.set_ylim(0, max(rates) * 1.3)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()

    fname = f"{OUTPUT_DIR}/{index_name}_violation_rates_{int((1-alpha)*100)}.png"
    fig.savefig(fname, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")
    return fname


# ═══════════════════════════════════════════════════════════════════════════
# 3. Tick Loss Comparison (Bar Chart)
# ═══════════════════════════════════════════════════════════════════════════

def plot_tick_loss(backtest_results: pd.DataFrame, alpha: float,
                   index_name: str, figsize=(10, 5)):
    ensure_output_dir()
    df = backtest_results[backtest_results["alpha"] == alpha].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=figsize)
    models = df["model"].values
    losses = df["tick_loss"].values
    colors = [COLORS.get(m, "gray") for m in models]

    bars = ax.bar(models, losses, color=colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, losses):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.00001,
                f"{val:.6f}", ha="center", va="bottom", fontsize=8)

    ax.set_title(f"{index_name} — Tick Loss ({int((1-alpha)*100)}% VaR)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Tick Loss (lower = better)")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()

    fname = f"{OUTPUT_DIR}/{index_name}_tick_loss_{int((1-alpha)*100)}.png"
    fig.savefig(fname, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")
    return fname


# ═══════════════════════════════════════════════════════════════════════════
# 4. Kupiec / Christoffersen Heatmap
# ═══════════════════════════════════════════════════════════════════════════

def plot_backtest_heatmap(backtest_results: pd.DataFrame, index_name: str,
                          figsize=(12, 5)):
    """Heatmap showing pass/fail for Kupiec and Christoffersen tests."""
    ensure_output_dir()
    records = []
    for _, row in backtest_results.iterrows():
        conf = f"{int((1-row['alpha'])*100)}%"
        records.append({
            "Model": row["model"],
            "Test": f"Kupiec ({conf})",
            "p-value": row["kupiec_pval"],
        })
        records.append({
            "Model": row["model"],
            "Test": f"Christoff. ({conf})",
            "p-value": row["chris_pval_cc"],
        })

    hdf = pd.DataFrame(records)
    pivot = hdf.pivot(index="Model", columns="Test", values="p-value")

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", center=0.05,
                linewidths=0.5, ax=ax, vmin=0, vmax=1,
                cbar_kws={"label": "p-value"})
    ax.set_title(f"{index_name} — Backtest p-values (green = pass, red = reject)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    fname = f"{OUTPUT_DIR}/{index_name}_backtest_heatmap.png"
    fig.savefig(fname, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")
    return fname


# ═══════════════════════════════════════════════════════════════════════════
# 5. Regime-Specific Violation Rates
# ═══════════════════════════════════════════════════════════════════════════

def plot_regime_violations(regime_results: pd.DataFrame, alpha: float,
                           index_name: str, figsize=(14, 6)):
    """Grouped bar chart of violation rates by regime and model."""
    ensure_output_dir()
    df = regime_results[regime_results["alpha"] == alpha].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=figsize)
    regimes = df["regime"].unique()
    models = df["model"].unique()
    x = np.arange(len(regimes))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        model_data = df[df["model"] == model]
        rates = [model_data[model_data["regime"] == r]["violation_rate"].values[0]
                 if r in model_data["regime"].values else 0
                 for r in regimes]
        ax.bar(x + i * width, rates, width, label=model,
               color=COLORS.get(model, "gray"), alpha=0.85)

    ax.axhline(alpha, color="red", linestyle="--", linewidth=1.5, label=f"Expected ({alpha})")
    ax.set_xticks(x + width * len(models) / 2)
    ax.set_xticklabels(regimes, rotation=30, ha="right")
    ax.set_ylabel("Violation Rate")
    ax.set_title(f"{index_name} — Violation Rates by Regime ({int((1-alpha)*100)}% VaR)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    fig.tight_layout()

    fname = f"{OUTPUT_DIR}/{index_name}_regime_violations_{int((1-alpha)*100)}.png"
    fig.savefig(fname, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")
    return fname


# ═══════════════════════════════════════════════════════════════════════════
# 6. Diebold-Mariano Results Table
# ═══════════════════════════════════════════════════════════════════════════

def plot_dm_heatmap(dm_results: pd.DataFrame, alpha: float,
                    index_name: str, figsize=(8, 6)):
    """Heatmap of DM test p-values between all model pairs."""
    ensure_output_dir()
    df = dm_results[dm_results["alpha"] == alpha].copy()
    if df.empty:
        return

    models = sorted(set(df["model1"].tolist() + df["model2"].tolist()))
    mat = pd.DataFrame(np.nan, index=models, columns=models)

    for _, row in df.iterrows():
        mat.loc[row["model1"], row["model2"]] = row["p_value"]
        mat.loc[row["model2"], row["model1"]] = row["p_value"]

    mat_vals = mat.values.copy()
    np.fill_diagonal(mat_vals, 1.0)
    mat = pd.DataFrame(mat_vals, index=mat.index, columns=mat.columns)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(mat.astype(float), annot=True, fmt=".3f", cmap="coolwarm_r",
                center=0.05, linewidths=0.5, ax=ax, vmin=0, vmax=0.2)
    ax.set_title(f"{index_name} — DM Test p-values ({int((1-alpha)*100)}% VaR)\n"
                 f"(< 0.05 = significantly different accuracy)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()

    fname = f"{OUTPUT_DIR}/{index_name}_dm_heatmap_{int((1-alpha)*100)}.png"
    fig.savefig(fname, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")
    return fname
