"""Train and evaluate Logistic Regression, Random Forest and XGBoost models."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"


def build_models() -> dict:
    """Models with sensible defaults; class imbalance handled where supported."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=2.8,  # ~ratio of negative to positive samples
            eval_metric="logloss",
            random_state=42,
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    """Compute the full classification metric suite."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }


def plot_roc_curves(models: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(models: dict, feature_names) -> None:
    """Top-15 feature importances for the tree models and |coef| for logistic."""
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feature_names)
        else:
            imp = pd.Series(abs(model.coef_[0]), index=feature_names)
        imp = imp.nlargest(15).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        imp.plot(kind="barh", color="steelblue", ax=ax)
        ax.set_title(f"Top 15 Features — {name}")
        fig.tight_layout()
        slug = name.lower().replace(" ", "_")
        fig.savefig(PLOTS_DIR / f"feature_importance_{slug}.png", dpi=150)
        plt.close(fig)


def train_and_evaluate(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Train all models, save them, and return a metrics comparison table."""
    MODELS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    models = build_models()
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        joblib.dump(model, MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    plot_roc_curves(models, X_test, y_test)
    plot_feature_importance(models, X_train.columns)

    comparison = pd.DataFrame(results).T.round(4)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv")
    return comparison, models
