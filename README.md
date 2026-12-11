# Freight Rate Prediction

Machine Learning Engineer assessment: predict `posted_rate` for freight loads.

**Author:** Rajesh Phulwaria · [GitHub](https://github.com/RajeshPhulwaria006)

## Results

Final model: **Linear SVM** (`LinearSVR`, `C=5.0`, `epsilon=0.5`)

| Chronological evaluation | Value |
|---|---:|
| 5-fold time-series CV MAE | 146.22 |
| Holdout MAE | 138.41 |
| Holdout median absolute error | 56.60 |
| Holdout RMSE | 642.35 |
| Holdout R² | 0.823 |

`validation.csv` has no labels, so these scores come from the last 20% of the development data.

## Data insights

- 48,000 labelled loads (Jan–Oct 2025); 12,000 to predict (Nov–Dec 2025).
- `distance` is the strongest numeric correlate of rate (r = 0.91).
- Rates are right-skewed, and a few extreme loads cause the largest errors.
- Reefer is the hardest segment: MAE 174, against 125 (Dry Van) and 130 (Flatbed).
- `quote_signal` changes the direction of its correlation with rate per mile between months, so treat it with caution.

## Data quality

| Issue | Handling |
|---|---|
| Missing `weight` (300) and `market_index` (374) | Rows dropped from development data; imputed by the pipeline at prediction time |
| Negative weights | Converted to absolute values |
| `rate_per_mile` derived from the target | Excluded from features to avoid leakage |

## Validation approach

The task predicts future loads, so data is split by date: the first 80% (Jan 1 – Aug 31) for training and the last 20% (Aug 31 – Oct 31) as holdout. Tuning uses `TimeSeriesSplit` with 5 expanding folds.

| Model | CV MAE | Holdout MAE |
|---|---:|---:|
| **Linear SVM** | **146.22** | 138.41 |
| Linear Regression | 163.04 | 141.73 |
| Random Forest | 176.39 | 135.45 |
| Decision Tree | 190.77 | 159.49 |

Linear SVM was chosen on CV MAE and won 4 of 5 folds. Random Forest scored slightly better on the holdout but was much less stable across time (fold MAE up to 278.6).

## Setup and run

Requires Python 3.12+. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python scripts/submission.py      # writes validation_predictions.csv
python scripts/make_december.py   # fills December file and runs score.py
python scripts/evaluate.py        # holdout metrics and plots
python score.py --predictions validation_predictions.csv --december-predictions data\december-chart-inputs.csv
```

To retrain, run `scripts/EDA.ipynb` and then `scripts/train-test.ipynb` (needs Jupyter).

## December prediction

![December 2025 predicted load rate](scorer_results/candidate_december.png)

The December inputs lack some model features. Coordinates come from each city's values in the training data. `market_index` and `quote_signal` are the same-day Dry Van medians from `validation.csv`. These two therefore vary with the date.

## Project structure

```text
data/              input CSVs and filled December file
processed_data/    cleaned development data
scripts/           notebooks and Python scripts
saved_model/       trained pipeline (joblib)
outputs/           holdout metrics and plots
scorer_results/    December chart
docs/              assessment brief, EDA and experiment notes
validation_predictions.csv
```

## Limitations and next steps

- The saved model is trained on Jan–Aug only; refit on Jan–Oct.
- Extreme rates are poorly predicted; try a log or rate-per-mile target.
- Test the model without `quote_signal`.