"""Predict validation.csv with the saved model, evaluate and plot.

validation.csv has no posted_rate, so accuracy is measured on the labelled
chronological holdout (last 20%); validation predictions get sanity checks.
Run from anywhere inside the repo: python scripts/predict_evaluate.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def add_features(frame):
    X = frame.copy()
    X["weight"] = X["weight"].abs()
    date = pd.to_datetime(X["date"])
    X["month"] = date.dt.month
    X["day_of_week"] = date.dt.dayofweek
    X["day_of_year"] = date.dt.dayofyear
    return X


def metrics(actual, pred):
    err = np.abs(actual - pred)
    return {
        "rows": len(actual),
        "MAE": mean_absolute_error(actual, pred),
        "Median_AE": np.median(err),
        "RMSE": mean_squared_error(actual, pred) ** 0.5,
        "R2": r2_score(actual, pred),
        "P95_AE": np.quantile(err, 0.95),
    }


def main():
    OUT.mkdir(exist_ok=True)
    model = joblib.load(ROOT / "saved_model/trained_model.joblib")

    # 1. Validation predictions
    val = pd.read_csv(ROOT / "data/validation.csv")
    raw = model.predict(add_features(val))
    low = int((raw <= 0).sum())
    val["predicted_rate"] = np.maximum(raw, 1.0).round(2)  # scorer needs > 0
    val[["load_id", "predicted_rate"]].to_csv(OUT / "validation_predictions.csv", index=False)

    # 2. Evaluation on labelled holdout
    data = pd.read_csv(ROOT / "processed_data/train-test-cleaned.csv")
    cut = int(len(data) * 0.8)
    train, test = data.iloc[:cut], data.iloc[cut:].copy()
    test["pred"] = model.predict(add_features(test))
    test["abs_error"] = (test.posted_rate - test.pred).abs()

    summary = pd.DataFrame([metrics(test.posted_rate, test.pred)])
    summary.to_csv(OUT / "holdout_metrics.csv", index=False)
    test["month"] = test.date.str[:7]
    segments = {
        col: test.groupby(col).abs_error.agg(["count", "mean", "median"])
        for col in ("equipment", "month")
    }

    val["rpm"] = val.predicted_rate / val.distance
    train_rpm = train.posted_rate / train.distance

    # Plots
    fig, ax = plt.subplots(3, 2, figsize=(14, 15))
    a = ax[0, 0]
    a.scatter(test.posted_rate, test.pred, s=6, alpha=0.3)
    top = test.posted_rate.max()
    a.plot([0, top], [0, top], "r--")
    a.set(title=f"Holdout: actual vs predicted (MAE {summary.MAE[0]:.1f})",
          xlabel="Actual", ylabel="Predicted")

    a = ax[0, 1]
    a.hist(test.abs_error.clip(upper=500), bins=50)
    a.axvline(summary.Median_AE[0], color="g", label=f"Median {summary.Median_AE[0]:.0f}")
    a.axvline(summary.MAE[0], color="r", label=f"Mean {summary.MAE[0]:.0f}")
    a.set(title="Holdout absolute error (values above 500 grouped)", xlabel="Error")
    a.legend()

    for a, (col, table) in zip(ax[1], segments.items()):
        bars = a.bar(table.index.astype(str), table["mean"])
        a.bar_label(bars, fmt="%.0f")
        a.set(title=f"Holdout MAE by {col}", ylabel="MAE")

    a = ax[2, 0]
    bins = np.linspace(0, 5, 60)
    a.hist(train_rpm, bins, alpha=0.5, density=True, label="Train actual")
    a.hist(val.rpm, bins, alpha=0.5, density=True, label="Validation predicted")
    a.set(title="Rate per mile: sanity check", xlabel="Rate per mile")
    a.legend()

    a = ax[2, 1]
    val.groupby(pd.to_datetime(val.date)).rpm.mean().plot(ax=a, label="Validation predicted")
    data.assign(rpm=data.posted_rate / data.distance).groupby(
        pd.to_datetime(data.date)).rpm.mean().plot(ax=a, label="Historical actual")
    a.set(title="Daily mean rate per mile", xlabel="")
    a.legend()

    fig.tight_layout()
    fig.savefig(OUT / "evaluation_dashboard.png", dpi=130)

    # Highlights
    print("\n=== HOLDOUT METRICS ===")
    print(summary.round(3).to_string(index=False))
    for col, table in segments.items():
        print(f"\n=== ERROR BY {col.upper()} ===\n{table.round(1)}")
    print("\n=== VALIDATION PREDICTIONS (no labels) ===")
    print(val.predicted_rate.describe().round(2))
    print(f"Clipped non-positive predictions: {low}")
    print(f"Mean rate/mile: train {train_rpm.mean():.3f}, validation {val.rpm.mean():.3f}")
    print(f"\nFiles saved in {OUT}")


if __name__ == "__main__":
    main()