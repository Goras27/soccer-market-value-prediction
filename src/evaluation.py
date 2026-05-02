"""
Evaluation Module
=================
Computes regression metrics and generates all visualization plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Plot style
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#0f1117",
    "axes.edgecolor": "#333",
    "axes.labelcolor": "#ccc",
    "text.color": "#ccc",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "grid.color": "#222",
    "font.family": "sans-serif",
    "font.size": 11,
})

ACCENT = "#00d4aa"
ACCENT2 = "#ff6b6b"
PALETTE = ["#00d4aa", "#6c5ce7", "#ff6b6b", "#fdcb6e", "#0984e3", "#e17055"]


def _ensure_dir():
    os.makedirs(config.FIGURES_DIR, exist_ok=True)


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true.clip(lower=1))) * 100
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def evaluate_all_models(models, X_test, y_test):
    all_scores = {}
    print(f"\n  {'Model':<25} {'MAE':>12} {'RMSE':>12} {'R²':>8} {'MAPE%':>8}")
    print("  " + "─" * 68)
    for name, model in models.items():
        preds = model.predict(X_test)
        m = compute_metrics(y_test, preds)
        all_scores[name] = m
        print(f"  {name:<25} {m['mae']:>12,.0f} {m['rmse']:>12,.0f} {m['r2']:>8.4f} {m['mape']:>7.1f}%")
    return all_scores


# ── EDA Plots ─────────────────────────────────────────────────

def plot_value_distribution(df):
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["market_value_eur"] / 1e6, bins=50, color=ACCENT, alpha=0.85, edgecolor="#0f1117")
    axes[0].set_xlabel("Market Value (€M)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Market Value Distribution", fontweight="bold")
    axes[1].hist(np.log1p(df["market_value_eur"]), bins=50, color="#6c5ce7", alpha=0.85, edgecolor="#0f1117")
    axes[1].set_xlabel("Log(Market Value)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Log-Transformed Distribution", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "01_value_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_position_boxplot(df):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    order = ["FW", "AM", "MF", "FB", "CB", "GK"]
    sns.boxplot(data=df, x="position", y="market_value_eur", order=order, palette=PALETTE, ax=ax, fliersize=2)
    ax.set_ylabel("Market Value (€)")
    ax.set_xlabel("Position")
    ax.set_title("Market Value by Position", fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"€{x/1e6:.0f}M"))
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "02_position_boxplot.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation_heatmap(df):
    _ensure_dir()
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, linewidths=0.5, annot_kws={"size": 7}, vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "03_correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_age_vs_value(df):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["age"], df["market_value_eur"] / 1e6, alpha=0.3, s=12, c=ACCENT, edgecolors="none")
    age_means = df.groupby("age")["market_value_eur"].mean() / 1e6
    ax.plot(age_means.index, age_means.values, color=ACCENT2, linewidth=2.5, label="Mean")
    ax.axvline(x=config.PEAK_AGE, color="#fdcb6e", linestyle="--", alpha=0.7, label=f"Peak age ({config.PEAK_AGE})")
    ax.set_xlabel("Age")
    ax.set_ylabel("Market Value (€M)")
    ax.set_title("Age vs. Market Value", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "04_age_vs_value.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── Model Evaluation Plots ────────────────────────────────────

def plot_model_comparison(all_scores):
    _ensure_dir()
    names = list(all_scores.keys())
    r2s = [all_scores[n]["r2"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, r2s, color=PALETTE[:len(names)], edgecolor="#0f1117", height=0.6)
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=10, color="#ccc")
    ax.set_xlabel("R² Score")
    ax.set_title("Model Comparison — Test R²", fontweight="bold")
    ax.set_xlim(0, max(r2s) * 1.12)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "05_model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_predicted_vs_actual(y_true, y_pred, model_name="Best Model"):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_true / 1e6, y_pred / 1e6, alpha=0.4, s=14, c=ACCENT, edgecolors="none")
    lims = [0, max(y_true.max(), y_pred.max()) / 1e6 * 1.05]
    ax.plot(lims, lims, "--", color=ACCENT2, linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual (€M)")
    ax.set_ylabel("Predicted (€M)")
    ax.set_title(f"Predicted vs Actual — {model_name}", fontweight="bold")
    ax.legend()
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "06_predicted_vs_actual.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_residuals(y_true, y_pred, model_name="Best Model"):
    _ensure_dir()
    residuals = (y_true - y_pred) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(y_pred / 1e6, residuals, alpha=0.35, s=12, c="#6c5ce7", edgecolors="none")
    axes[0].axhline(0, color=ACCENT2, linewidth=1.2, linestyle="--")
    axes[0].set_xlabel("Predicted (€M)")
    axes[0].set_ylabel("Residual (€M)")
    axes[0].set_title(f"Residuals vs Predicted — {model_name}", fontweight="bold")
    axes[1].hist(residuals, bins=50, color="#6c5ce7", alpha=0.8, edgecolor="#0f1117")
    axes[1].axvline(0, color=ACCENT2, linewidth=1.2, linestyle="--")
    axes[1].set_xlabel("Residual (€M)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "07_residuals.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance(model, feature_names, top_n=15):
    _ensure_dir()
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        print("  ⚠ Model has no feature_importances_ — skipping plot")
        return
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(idx)), importances[idx], color=ACCENT, edgecolor="#0f1117", height=0.65)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top-{top_n} Feature Importances", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, "08_feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_eda_plots(df):
    print("\n  Generating EDA plots …")
    plot_value_distribution(df)
    plot_position_boxplot(df)
    plot_correlation_heatmap(df)
    plot_age_vs_value(df)
    print("  ✓ 4 EDA plots saved")


def generate_evaluation_plots(models, all_scores, X_test, y_test, feature_names):
    print("\n  Generating evaluation plots …")
    plot_model_comparison(all_scores)
    best_name = max(all_scores, key=lambda k: all_scores[k]["r2"])
    best_model = models[best_name]
    y_pred = best_model.predict(X_test)
    plot_predicted_vs_actual(y_test, y_pred, best_name)
    plot_residuals(y_test, y_pred, best_name)
    # For feature importance, use best tree-based model (has feature_importances_)
    tree_models = {k: v for k, v in models.items() if hasattr(v, "feature_importances_")}
    if tree_models:
        best_tree_name = max(tree_models, key=lambda k: all_scores[k]["r2"])
        plot_feature_importance(tree_models[best_tree_name], feature_names)
        print(f"  ✓ 4 evaluation plots saved (best model: {best_name}, feature imp: {best_tree_name})")
    else:
        print(f"  ✓ 3 evaluation plots saved (best model: {best_name}, no tree model for feature imp)")
