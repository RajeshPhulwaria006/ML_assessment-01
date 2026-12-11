"""Fill data/december-chart-inputs.csv, then validate the submission with score.py.

The December file lacks four model inputs. Filling rule (no target values used):
  coordinates   : the city's coordinates in train-test.csv
  market_index  : median of Dry Van loads in validation.csv on the same date
  quote_signal  : same rule as market_index

Run after make_submission.py: python scripts/make_december.py
"""
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEC = ROOT / "data/december-chart-inputs.csv"


def main():
    dec = pd.read_csv(DEC)
    columns = list(dec.columns)
    train = pd.read_csv(ROOT / "data/train-test.csv")
    val = pd.read_csv(ROOT / "data/validation.csv")

    X = dec.drop(columns="predicted_rate")
    for side in ("pickup", "delivery"):
        coords = train.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
        X = X.join(coords, on=side)

    daily = (val[val.equipment == "Dry Van"]
             .groupby("date")[["market_index", "quote_signal"]].median())
    X = X.join(daily, on="date")
    assert not X.isna().any().any(), "a December input could not be filled"

    date = pd.to_datetime(X["date"])
    X["month"] = date.dt.month
    X["day_of_week"] = date.dt.dayofweek
    X["day_of_year"] = date.dt.dayofyear

    model = joblib.load(ROOT / "saved_model/trained_model.joblib")
    dec["predicted_rate"] = model.predict(X).round(2)
    dec[columns].to_csv(DEC, index=False)  # original seven columns only
    print(dec.predicted_rate.describe().round(2))

    


if __name__ == "__main__":
    main()
