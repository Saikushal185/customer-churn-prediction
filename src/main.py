"""End-to-end pipeline: load -> clean -> EDA -> encode -> train -> evaluate.

Run from the project root:
    python src/main.py
"""

from business import run_business_analysis
from data_preprocessing import clean_data, encode_features, load_raw_data, split_and_scale
from eda import run_eda
from train_models import train_and_evaluate


def main() -> None:
    print("1/5 Loading and cleaning data...")
    df_clean = clean_data(load_raw_data())
    print(f"    {len(df_clean)} rows, churn rate {df_clean['Churn'].mean():.1%}")

    print("2/5 Running EDA...")
    df_encoded = encode_features(df_clean)
    run_eda(df_clean, df_encoded)

    print("3/5 Splitting and scaling...")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df_encoded)

    print("4/5 Training and evaluating models...")
    comparison, models = train_and_evaluate(X_train, X_test, y_train, y_test)
    print("\nModel comparison:\n")
    print(comparison.to_string())

    print("\n5/5 Business analysis: calibration + expected-value targeting...")
    best_name = comparison["ROC-AUC"].idxmax()
    run_business_analysis(models[best_name], best_name,
                          X_train, X_test, y_train, y_test, scaler)
    print("\nDone. Models in models/, plots in reports/plots/.")


if __name__ == "__main__":
    main()
