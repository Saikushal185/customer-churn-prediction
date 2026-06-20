"""Exploratory data analysis: saves all figures to reports/plots/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend so the script runs without a display
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

PLOTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "plots"


def _save(fig, name: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / name, dpi=150)
    plt.close(fig)


def plot_churn_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Churn", hue="Churn", palette="Set2", legend=False, ax=ax)
    ax.set_title("Churn Distribution (0 = Stayed, 1 = Churned)")
    _save(fig, "churn_distribution.png")


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.histplot(data=df, x=col, hue="Churn", bins=30, kde=True, ax=ax)
        ax.set_title(f"{col} by Churn")
    _save(fig, "numeric_distributions.png")


def plot_categorical_churn_rates(df: pd.DataFrame) -> None:
    """Churn rate per category for the most business-relevant columns."""
    cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col in zip(axes.ravel(), cols):
        rates = df.groupby(col)["Churn"].mean().sort_values(ascending=False)
        sns.barplot(x=rates.index, y=rates.values, hue=rates.index, palette="rocket", legend=False, ax=ax)
        ax.set_title(f"Churn Rate by {col}")
        ax.set_ylabel("Churn rate")
        ax.tick_params(axis="x", rotation=20)
    _save(fig, "categorical_churn_rates.png")


def plot_correlation_heatmap(df_encoded: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 11))
    corr = df_encoded.corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Feature Correlation Heatmap")
    _save(fig, "correlation_heatmap.png")


def run_eda(df_clean: pd.DataFrame, df_encoded: pd.DataFrame) -> None:
    """Generate and save every EDA figure."""
    plot_churn_distribution(df_clean)
    plot_numeric_distributions(df_clean)
    plot_categorical_churn_rates(df_clean)
    plot_correlation_heatmap(df_encoded)
    print(f"EDA plots saved to {PLOTS_DIR}")
