"""Fill the prediction template using the saved model.

Usage: python scripts/make_submission.py
Output: validation_predictions.csv in the repo root.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from score import validate_predictions  # official format checks


val = pd.read_csv(ROOT / "data/validation.csv")
template = pd.read_csv(ROOT / "data/validation-predictions-template.csv")
assert val.load_id.is_unique and template.load_id.is_unique
assert set(val.load_id) == set(template.load_id), "load_id mismatch"

X = val.copy()
X["weight"] = X["weight"].abs()  # same fix as training
date = pd.to_datetime(X["date"])
X["month"] = date.dt.month
X["day_of_week"] = date.dt.dayofweek
X["day_of_year"] = date.dt.dayofyear

model = joblib.load(ROOT / "saved_model/trained_model.joblib")
preds = pd.Series(model.predict(X), index=val.load_id)  # pipeline imputes gaps
assert np.isfinite(preds).all() and (preds > 0).all(), "invalid predictions"

# Match by load_id, keeping the template's row order
template["predicted_rate"] = template.load_id.map(preds).round(2)
validate_predictions(template)
template.to_csv(ROOT / "validation_predictions.csv", index=False)

validate_predictions(pd.read_csv(ROOT / "validation_predictions.csv"))
print(f"Saved {len(template):,} predictions; all format checks passed.")
print(template.head().to_string(index=False))

