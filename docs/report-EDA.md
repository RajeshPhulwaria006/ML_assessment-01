# Exploratory Data Analysis (EDA) Report

**Project:** Freight Rate Prediction --- ML Assessment 01\
**Notebook:**
[`scripts/EDA.ipynb`](https://github.com/RajeshPhulwaria006/ML_assessment-01/blob/main/scripts/EDA.ipynb)\
**Dataset loaded:** `data/train-test.csv`\
**Target variable:** `posted_rate`

------------------------------------------------------------------------

## 1. Objective

The objective of this EDA is to understand the freight-load dataset,
inspect data quality, study the target distribution, review categorical
and geographic features, identify relationships with the target, and
determine what should be addressed before model training.

## 2. Dataset overview

The notebook loads `train-test.csv` and inspects its first rows, schema,
shape, missing values, and column names.

  Item                        Finding
  --------------------------- --------------------------
  Rows                        48,000
  Columns                     14
  Numeric columns             9
  Object columns              5
  Target                      `posted_rate`
  Date range                  2025-01-01 to 2025-10-31
  Invalid dates               0
  Pickup city categories      64
  Delivery city categories    64
  Equipment categories        3
  Reported DataFrame memory   Approximately 5.1 MB

The columns represent load ID, pickup and delivery cities, their
coordinates, distance, equipment, weight, date, market index, quote
signal, and posted freight rate.

## 3. Missing-value analysis

The notebook checks missing values with `df.isnull().sum()`.

  Column                Missing values   Missing percentage
  ------------------- ---------------- --------------------
  `weight`                         300               0.625%
  `market_index`                   374               0.779%
  All other columns             0 each              0% each

**Insight:** Missingness is limited to two features, but these values
still need a deliberate treatment before model training. For a standard
ML pipeline, imputation should be fitted on the training split only,
then applied to the test split. Missing values should not be filled
using statistics calculated from the complete dataset.

The notebook reports the missing counts; it does not implement
imputation.

## 4. Target analysis --- `posted_rate`

The notebook plots a 30-bin histogram and calculates descriptive
statistics.

  Statistic                    Value
  ---------------------- -----------
  Count                       48,000
  Mean                      2,373.98
  Standard deviation        1,486.49
  Minimum                      57.22
  1st percentile              327.17
  25th percentile (Q1)      1,251.56
  Median                    2,030.76
  75th percentile (Q3)      3,330.75
  99th percentile           5,972.83
  Maximum                  25,533.00

### Plot explanation: Posted-rate histogram

The histogram shows how frequently different freight rates occur. The
distribution is right-skewed: the mean is above the median, and the
maximum is much higher than the 99th percentile.

**Highlights** - Half of the observed rates are at or below
approximately 2,030.76. - The middle 50% lie between approximately
1,251.56 and 3,330.75. - The maximum value of 25,533 is far above the
99th percentile and should be inspected. - Do not automatically remove
extreme rates: first check whether they are valid high-cost loads or
data errors.

## 5. Weight distribution and data-quality concern

The notebook plots `weight` using a 20-bin histogram. The plotted
distribution contains suspicious negative values, which are not
physically meaningful as freight weights.

**Action discussed during the analysis:** if negative signs are
confirmed to be data-entry or sign errors, convert the values to their
absolute values:

``` python
df["weight"] = df["weight"].abs()
```

This transformation should only be used if that assumption is valid. It
does not resolve missing weights, and unusually large positive values
should be checked separately. Preserve the original values or a copy of
the original column before changing them so that the correction is
traceable.

**Important reproducibility note:** the committed notebook currently
contains the weight histogram but does not show the absolute-value
correction. If the correction was made in a later local version, rerun
and save that version so the report and notebook match.

## 6. Categorical feature cardinality

The notebook counts the number of distinct values in selected
categorical columns.

  Feature         Unique values
  ------------- ---------------
  `pickup`                   64
  `delivery`                 64
  `equipment`                 3

**Insight:** pickup and delivery contain many city categories, while
equipment has only three. For common tabular models, categorical
encoding will be required. One-hot encoding is a reasonable baseline for
these fields. If new cities or equipment types can appear in validation
or production, configure the encoder to handle unknown categories.

The notebook counts categories but does not plot their frequency
distributions or compare rates by category.

## 7. Geographic coordinate ranges

The notebook checks minimum and maximum values for the four coordinate
columns.

  Feature               Minimum     Maximum
  ---------------- ------------ -----------
  `pickup_lat`         28.35765    44.30296
  `pickup_lon`       -121.69849   -69.50000
  `delivery_lat`       28.35765    44.30296
  `delivery_lon`     -121.69849   -69.50000

### Interpretation

These ranges are broadly compatible with locations in the contiguous
United States, but min/max checks alone cannot verify that each
coordinate belongs to its stated city.

**Highlight:** the sample row for Baltimore has a delivery longitude of
approximately `-72.74564`, which appears inconsistent with Baltimore's
actual longitude (around `-76.6`). Validate city-to-coordinate mappings
and investigate whether the coordinates, city labels, or both are
incorrect. Incorrect geographic data can reduce model reliability.

## 8. Date analysis

The notebook converts `date` to datetime using `errors="coerce"` and
checks the date range and invalid values.

  Check                            Result
  -------------------------------- ------------
  Earliest date                    2025-01-01
  Latest date                      2025-10-31
  Invalid dates after conversion   0

**Insight:** dates are parseable and span ten calendar months. Before
training, derive any useful time features (for example, month or day of
week) and check whether rates change over time. If the model is intended
to predict future loads, a chronological train-test split is usually
more realistic than a random split. Confirm the dates in the
assessment's validation and December chart files before selecting the
final cutoff.

The notebook checks date validity and range; it does not yet plot a time
trend or implement a temporal split.

## 9. Correlation analysis

The notebook calculates Pearson correlations among numeric columns and
sorts their correlation with `posted_rate`.

  ------------------------------------------------------------------------
  Feature                           Correlation with Interpretation
                                       `posted_rate` 
  --------------------- ---------------------------- ---------------------
  `distance`                               +0.908519 Very strong positive
                                                     linear relationship

  `pickup_lon`                             -0.255058 Moderate negative
                                                     linear relationship

  `delivery_lon`                           -0.257086 Moderate negative
                                                     linear relationship

  `pickup_lat`                             -0.090873 Weak negative linear
                                                     relationship

  `delivery_lat`                           -0.091970 Weak negative linear
                                                     relationship

  `quote_signal`                           -0.039858 Very weak linear
                                                     relationship

  `weight`                                 +0.034840 Very weak linear
                                                     relationship in the
                                                     available
                                                     observations

  `market_index`                           +0.034165 Very weak linear
                                                     relationship in the
                                                     available
                                                     observations
  ------------------------------------------------------------------------

### Main finding

`distance` is the strongest single numeric linear signal found in this
analysis. Its correlation of approximately **+0.909** means that longer
loads generally have higher posted rates in this dataset.

Longitude has a moderate negative correlation, but this may reflect the
geographic distribution of routes rather than a direct causal effect.
The weak individual correlations for weight, market index, and quote
signal do not prove those features are useless: they may have nonlinear
effects or become useful in combination with other features.

**Caution:** correlation is not causation. Pearson correlation measures
linear association and can be affected by outliers. Also, the
correlations for `weight` and `market_index` use available non-missing
pairs; missing values still need to be handled for modeling.

## 10. Numerical feature distribution plots

The exploratory histogram grid includes `pickup_lat`, `pickup_lon`,
`delivery_lat`, `delivery_lon`, `distance`, `weight`, `market_index`,
`quote_signal`, and `posted_rate`.

  -----------------------------------------------------------------------
  Plot                                Short explanation and highlight
  ----------------------------------- -----------------------------------
  `pickup_lat`                        Multiple peaks likely reflect
                                      repeated pickup locations/cities.
                                      Check city-coordinate consistency.

  `pickup_lon`                        Multiple geographic clusters are
                                      visible. Longitude alone should not
                                      be treated as a route or causal
                                      signal.

  `delivery_lat`                      Multiple peaks reflect repeated
                                      destination locations. Validate
                                      against delivery city names.

  `delivery_lon`                      Clustered longitude values reflect
                                      repeated destinations; check
                                      suspicious city-coordinate pairs.

  `distance`                          Right-skewed: many
                                      shorter/mid-range loads and fewer
                                      long-distance loads. Distance is
                                      strongly correlated with rate.

  `weight`                            Negative values appear in the
                                      supplied plot and require
                                      investigation before modeling.
                                      Missing weights also need
                                      imputation.

  `market_index`                      The plot has multiple
                                      concentrations rather than a single
                                      simple bell shape. Its Pearson
                                      correlation with rate is near zero,
                                      but nonlinear or conditional
                                      effects remain possible.

  `quote_signal`                      Most values cluster around
                                      approximately 2, with tails on
                                      either side. Its linear correlation
                                      with rate is very weak.

  `posted_rate`                       Right-skewed with a long high-value
                                      tail. Inspect extreme observations
                                      and use metrics that reflect the
                                      assessment's objective.
  -----------------------------------------------------------------------

The notebook itself contains individual target and weight histograms;
the full numerical-feature histogram grid was also examined during the
analysis. Interpret distribution plots as descriptive evidence, not
proof of data errors or feature importance.

## 11. Data cleaning and feature preparation: current status

  -----------------------------------------------------------------------
  Task                                Status based on the notebook
                                      reviewed
  ----------------------------------- -----------------------------------
  Load dataset and inspect first rows Completed

  Inspect schema and shape            Completed

  Count missing values                Completed

  Plot `posted_rate` histogram        Completed

  Plot `weight` histogram             Completed

  Calculate target descriptive        Completed
  statistics                          

  Count categorical unique values     Completed

  Check coordinate min/max            Completed

  Parse dates and count invalid dates Completed

  Calculate numeric correlations with Completed
  target                              

  Correct negative weights            Discussed; not present in committed
                                      notebook

  Impute missing values               Not implemented

  Check duplicate rows and duplicate  Not shown
  load IDs                            

  Validate city-coordinate pairs      Recommended, not implemented

  Systematic outlier investigation    Not implemented

  Categorical encoding and feature    Not implemented
  pipeline                            

  Train-test split and model          Not implemented in this notebook
  evaluation                          
  -----------------------------------------------------------------------

## 12. Recommendations before model training

1.  **Investigate negative weights.** Use absolute values only if the
    negative sign is known to be an error; retain an auditable copy of
    the original data.
2.  **Handle missing values.** Impute `weight` and `market_index` using
    training data only.
3.  **Check duplicates and identifiers.** Confirm whether `load_id` is
    unique and whether exact duplicate rows exist. Exclude `load_id`
    from predictive features unless there is a justified, leakage-safe
    reason to use it.
4.  **Validate geographic information.** Confirm that each city maps
    consistently to its coordinates, and check the distance feature for
    implausible route values.
5.  **Investigate extreme rates.** Inspect the largest target values
    with their distances, equipment types, and route information before
    deciding whether to retain them.
6.  **Encode categorical features.** Start with pickup, delivery, and
    equipment; ensure the encoder handles unseen categories.
7.  **Use leakage-safe validation.** Prefer a chronological holdout if
    the task is to predict future rates. Fit imputers, encoders, and
    scalers on training data only.
8.  **Establish a baseline.** Compare a simple distance-based model with
    a model using distance, locations, equipment, date, weight, market
    index, and quote signal.
9.  **Evaluate with appropriate metrics.** Report MAE, RMSE, and R² on
    unseen data. MAE is easy to interpret; RMSE penalizes large misses
    more heavily. Follow the assessment's specified metric if one is
    provided.
10. **Confirm feature availability.** Ensure every feature used for
    training will also be present in validation and December chart
    inputs at prediction time.

Avoid creating a feature such as
`rate_per_mile = posted_rate / distance` and using it to predict
`posted_rate`: it directly uses the target and causes data leakage.

## 13. Overall conclusion

The EDA identifies **distance as the clearest numeric predictor of
`posted_rate`**, with a Pearson correlation of approximately +0.909. The
target distribution is right-skewed, the dataset has limited missingness
in `weight` and `market_index`, and the city and equipment columns
provide categorical information that may improve a model.

The most important issues to resolve are the suspicious negative
weights, possible city-coordinate mismatches, missing-value treatment,
and validation strategy. The notebook is a useful exploratory starting
point; cleaning, feature engineering, a leakage-safe train-test split,
and model evaluation are the next steps.

------------------------------------------------------------------------

*Reproducibility note: findings above reflect the reviewed committed
notebook and the plots shared during the analysis. Changes made only in
a local notebook should be rerun and committed before treating them as
part of the reproducible workflow.*
