# Freight Rate Prediction: Experiments and Model Selection

**Notebooks:** `scripts/EDA.ipynb`, `scripts/train-test.ipynb`
**Target:** `posted_rate` (regression)
**Saved model:** `saved_model/trained_model.joblib` (Linear SVM pipeline)
**Primary metric:** MAE (lower is better)

## 1. Data

| File | Rows | Dates (2025) | Role |
|---|---:|---|---|
| `data/train-test.csv` | 48,000 | Jan 1 – Oct 31 | Labelled raw data |
| `processed_data/train-test-cleaned.csv` | 47,327 | Jan 1 – Oct 31 | Modelling input |
| `data/validation.csv` | 12,000 | Nov 1 – Dec 31 | Unlabelled, to be predicted |
| `data/december-chart-inputs.csv` | 31 | Dec 1 – Dec 31 | Daily inputs for the December chart |

## 2. EDA and cleaning (`EDA.ipynb`)

- Missing values: `weight` 300, `market_index` 374. These rows were dropped (673 in total).
- 289 negative weights (counted after the drop) were converted to absolute values.
- No duplicate rows or load IDs; no invalid dates.
- 64 pickup cities, 64 delivery cities, 3 equipment types.
- `distance` is the strongest numeric correlate of the target (r = 0.91).
- The target is right-skewed: median about 2,030, maximum 25,533.
- `rate_per_mile` was derived for analysis. It is computed from the target, so it is excluded from model features to avoid leakage.

## 3. Modelling setup (`train-test.ipynb`)

**Features**
- Numeric: pickup and delivery coordinates, `distance`, `weight`, `market_index`, `quote_signal`, `month`, `day_of_week`, `day_of_year`
- Categorical: `pickup`, `delivery`, `equipment`

**Pipeline**
- Numeric: median imputation, plus `StandardScaler` for Linear Regression and Linear SVM
- Categorical: most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`, `min_frequency=10`)

**Search grids (`GridSearchCV`, scored on MAE)**

| Model | Grid |
|---|---|
| Linear Regression | `fit_intercept`: True, False |
| Linear SVM | `C`: 0.1, 1, 5; `epsilon`: 0.1, 0.5 |
| Decision Tree | `max_depth`: 6, 10, 15; `min_samples_leaf`: 10, 25, 50; `max_features`: None, sqrt, 0.5 |
| Random Forest | `n_estimators`: 100; `max_depth`: 10, 15; `min_samples_leaf`: 10, 25; `max_features`: sqrt, 0.3 |

## 4. Experiment 1: random 80/20 split, shuffled 5-fold CV

Train 37,861 rows, test 9,466 rows.

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| **Random Forest** | **124.76** | **122.30** | **610.66** | **0.832** |
| Linear SVM | 131.10 | 130.56 | 615.11 | 0.829 |
| Linear Regression | 142.11 | 141.36 | 615.21 | 0.829 |
| Decision Tree | 154.09 | 152.54 | 621.68 | 0.826 |

**Outcome:** Random Forest was best. However, a shuffled split lets the model learn from loads dated after the ones it is tested on, which does not match the task of predicting November and December.

## 5. Experiment 2: chronological split, `TimeSeriesSplit`

- Train: first 80% (Jan 1 – Aug 31)
- Test: last 20% (Aug 31 – Oct 31). Aug 31 appears on both sides because the split is by row.
- CV: 5 expanding-window folds inside the training period

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| **Linear SVM** (selected) | **146.22** | 138.41 | 642.35 | 0.823 |
| Linear Regression | 163.04 | 141.73 | 640.59 | 0.824 |
| Random Forest | 176.39 | **135.45** | **638.88** | **0.825** |
| Decision Tree | 190.77 | 159.49 | 647.37 | 0.820 |

### MAE per CV fold
Fold values were recomputed from the repo data for this document; the CV means and test MAEs match the notebook.

| Fold | Validation window | Linear SVM | Linear Reg. | Random Forest | Decision Tree |
|---|---|---:|---:|---:|---:|
| 1 | Feb 10 – Mar 23 | **128.6** | 147.5 | 144.6 | 155.5 |
| 2 | Mar 23 – May 1 | **171.3** | 201.5 | 278.6 | 259.6 |
| 3 | May 1 – Jun 10 | **135.1** | 140.7 | 142.9 | 166.2 |
| 4 | Jun 10 – Jul 21 | 156.7 | 158.6 | **146.9** | 180.1 |
| 5 | Jul 21 – Aug 31 | **139.5** | 166.9 | 169.0 | 192.5 |

## 6. Why Linear SVM for chronological data

1. **Lowest CV MAE:** 146.22, about 17 lower than Linear Regression and 30 lower than Random Forest.
2. **More consistent over time:** it won 4 of 5 folds. Its fold MAE ranged from 128.6 to 171.3, against 142.9 to 278.6 for Random Forest. Even without fold 2, it averages about 140 against 151.
3. **Selection without using the test set:** the model was chosen on CV. Picking Random Forest for its test score would make that test score an optimistic estimate.
4. **Less sensitive to extreme rates:** its epsilon-insensitive loss penalises errors linearly, so very large rates pull the fit less than under squared error. This is a likely reason it beats Linear Regression, not something tested separately.
5. **Future dates:** tree models cannot extrapolate beyond the values seen in training. A linear model can, although a linear date trend may also be wrong for November and December.

**Trade-off:** Random Forest scored about 3 lower on holdout MAE (135.45 vs 138.41). Linear SVM is preferred for its stability across time windows, not because it wins every metric.

## 7. Error analysis (Linear SVM, chronological test)

| Statistic | Absolute error |
|---|---:|
| Median | 56.60 |
| Mean (MAE) | 138.41 |
| 95th percentile | 294.66 |
| Maximum | 16,412.90 |

Typical errors are small, but a few very high-rate loads are heavily under-predicted (for example, actual 20,132 vs predicted 3,719). This explains why RMSE (642) is far above MAE.

## 8. Saved model

Saved configuration: `LinearSVR(C=5.0, epsilon=0.5, max_iter=2000, random_state=42)` with its preprocessing, fitted on the Jan – Aug training portion. Created with scikit-learn 1.8.0.

```python
import joblib
import pandas as pd

model = joblib.load("saved_model/trained_model.joblib")
df = pd.read_csv("data/validation.csv")

df["weight"] = df["weight"].abs()   # same fix as training
date = pd.to_datetime(df["date"])
df["month"] = date.dt.month
df["day_of_week"] = date.dt.dayofweek
df["day_of_year"] = date.dt.dayofyear

df["predicted_rate"] = model.predict(df)
```

## 9. Limitations and next steps

- Refit the chosen pipeline on all Jan – Oct data before final predictions.
- Best `C` and `epsilon` are at the upper edge of the grid; try larger values.
- Try a log-transformed target or rate-per-mile as the target for the extreme loads.
- Drop missing rows less aggressively; the pipeline can already impute them.
- `december-chart-inputs.csv` lacks coordinates, `market_index` and `quote_signal`. These must be supplied before using this model on it.
- Add `scikit-learn==1.8.0` and `joblib` to `requirements.txt`.
- Generate `validation_predictions.csv` and the December chart; neither is in the repo yet.
- Update `docs/report-EDA.md`: it says the weight correction is not in the notebook, but it now is.
