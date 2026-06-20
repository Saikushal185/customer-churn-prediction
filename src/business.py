"""Turn churn probabilities into money: calibration + expected-value targeting.

A ranked churn score is only useful if (a) the probabilities are *calibrated*
(a "70% churn" group really churns ~70% of the time) and (b) we target the
customers whose retention is worth the most, not just the most likely to leave.

This module adds:
  1. A reliability curve + Brier score, with optional isotonic recalibration.
  2. Expected-value retention targeting that weights churn probability by each
     customer's value (MonthlyCharges), then shows the ROI of targeting the top
     decile vs. spending the same budget at random.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"

# --- Retention-economics assumptions (documented, editable) ---
RETENTION_OFFER_COST = 50.0   # $ spent per customer we proactively contact
OFFER_SUCCESS_RATE = 0.30     # fraction of would-be churners the offer retains
VALUE_HORIZON_MONTHS = 12     # months of margin a saved customer is worth


def plot_reliability(y_test, proba_raw, proba_cal, name: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfectly calibrated")
    for proba, lbl in [(proba_raw, f"{name} (raw)"), (proba_cal, f"{name} (isotonic)")]:
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=lbl)
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration (reliability) curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)


def calibrate(best_model, X_train, y_train, X_test, y_test, name: str):
    """Isotonic recalibration via cross-val; reports Brier before/after."""
    cal = CalibratedClassifierCV(best_model, method="isotonic", cv=5)
    cal.fit(X_train, y_train)
    proba_raw = best_model.predict_proba(X_test)[:, 1]
    proba_cal = cal.predict_proba(X_test)[:, 1]
    brier_raw = brier_score_loss(y_test, proba_raw)
    brier_cal = brier_score_loss(y_test, proba_cal)
    plot_reliability(y_test, proba_raw, proba_cal, name)
    print(f"\nCalibration ({name}): Brier {brier_raw:.4f} raw -> {brier_cal:.4f} isotonic "
          f"(lower is better).")
    pd.DataFrame([{"model": name, "brier_raw": brier_raw, "brier_isotonic": brier_cal}]
                 ).to_csv(REPORTS_DIR / "calibration.csv", index=False)
    return cal, proba_cal


def expected_value_targeting(proba, monthly_charges, y_test) -> pd.DataFrame:
    """Rank customers by expected retention value and compare top-decile
    targeting against random targeting of the same budget."""
    clv = monthly_charges * VALUE_HORIZON_MONTHS
    # Expected net value of contacting a customer:
    #   p(churn) * P(offer works) * CLV  -  offer cost
    exp_value = proba * OFFER_SUCCESS_RATE * clv - RETENTION_OFFER_COST

    d = pd.DataFrame({
        "proba": proba, "clv": clv, "exp_value": exp_value,
        "churned": np.asarray(y_test),
    }).sort_values("exp_value", ascending=False).reset_index(drop=True)

    n = len(d)
    decile = max(1, n // 10)
    # Realised value of actually-churned customers we'd have saved.
    def realised(sub):
        saved = sub["churned"] * OFFER_SUCCESS_RATE * sub["clv"]
        return float(saved.sum() - RETENTION_OFFER_COST * len(sub))

    top = realised(d.head(decile))
    rng = np.random.default_rng(42)
    rand = float(np.mean([realised(d.sample(decile, random_state=int(s)))
                          for s in rng.integers(0, 1e6, 20)]))

    summary = pd.DataFrame([
        {"strategy": f"Target top {decile} by expected value", "net_value": round(top, 0)},
        {"strategy": f"Target {decile} at random (avg of 20)", "net_value": round(rand, 0)},
        {"strategy": "Uplift from smart targeting", "net_value": round(top - rand, 0)},
    ])
    summary.to_csv(REPORTS_DIR / "retention_targeting.csv", index=False)
    print("\nExpected-value retention targeting (top decile vs random):")
    print(summary.to_string(index=False))
    return summary


def plot_gains(proba, monthly_charges, y_test) -> None:
    """Cumulative net value vs. fraction of customers contacted (a profit curve)."""
    clv = monthly_charges * VALUE_HORIZON_MONTHS
    order = np.argsort(-proba)
    churned = np.asarray(y_test)[order]
    clv_ord = np.asarray(clv)[order]
    net = np.cumsum(churned * OFFER_SUCCESS_RATE * clv_ord - RETENTION_OFFER_COST)
    frac = np.arange(1, len(net) + 1) / len(net)
    best_i = int(net.argmax())

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(frac, net, color="seagreen")
    ax.axvline(frac[best_i], ls="--", color="red",
               label=f"optimal: contact top {frac[best_i]:.0%} (net ${net[best_i]:,.0f})")
    ax.set_xlabel("Fraction of customers contacted (ranked by churn risk)")
    ax.set_ylabel("Cumulative net value ($)")
    ax.set_title("Retention campaign profit curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "profit_curve.png", dpi=150)
    plt.close(fig)


def run_business_analysis(best_model, best_name, X_train, X_test, y_train, y_test, scaler):
    """Recover unscaled MonthlyCharges, then run calibration + EV targeting."""
    # X_test numeric cols are standardized; invert to dollars for value calc.
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    unscaled = scaler.inverse_transform(X_test[numeric])
    monthly_charges = pd.Series(unscaled[:, 1], index=X_test.index).clip(lower=0)

    _, proba_cal = calibrate(best_model, X_train, y_train, X_test, y_test, best_name)
    expected_value_targeting(proba_cal, monthly_charges.to_numpy(), y_test)
    plot_gains(proba_cal, monthly_charges.to_numpy(), y_test)
