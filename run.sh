#!/usr/bin/env bash
# Run the full churn pipeline: cleaning -> EDA -> training -> reports.
set -e
cd "$(dirname "$0")"
python3 src/main.py
echo "Done. See reports/plots/ and reports/model_comparison.csv"
