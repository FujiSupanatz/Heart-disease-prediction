# Heart Disease Prediction: EDA Summary

## Dataset shape

- `train.csv`: 223,084 rows
- Labeled rows usable for supervised training: 221,390 rows
- Rows with missing target (`History of HeartDisease or Attack`): 1,694 rows
- `test.csv`: 74,361 rows
- Feature count: 18 usable predictors after dropping `ID`

## Immediate modeling implications

- Drop `ID` from training and prediction features.
- Exclude the 1,694 train rows with missing target from supervised training.
- Train data has missing values but test data is fully populated, so missingness itself may carry signal.
- The target is imbalanced:
  - `No`: 203,322 rows (91.84%)
  - `Yes`: 18,068 rows (8.16%)
- Use stratified validation and a metric that handles imbalance well. If Kaggle evaluates probabilities, optimize a probabilistic model instead of hard labels.

## Missing values in train

- `Told High Cholesterol`: 32,186 rows missing (14.43%)
- `Body Mass Index`: 11,782 rows missing (5.28%)
- Target missing: 1,694 rows (0.76%)
- Other columns have negligible missingness.

## Feature types

- Numeric:
  - `Body Mass Index`
  - `Age`
- Ordered categorical:
  - `General Health`
  - `Education Level`
  - `Income Level`
- Binary categorical:
  - Most remaining predictors are `Yes`/`No`
  - `Sex` is `Male`/`Female`

## Strong target signals from univariate rates

- `Diagnosed Stroke = Yes`: 37.69% positive rate
- `General Health = Very Poor`: 31.99%
- `Difficulty Walking = Yes`: 21.79%
- `Diagnosed Diabetes = Yes`: 20.49%
- `High Blood Pressure = Yes`: 15.71%
- `Told High Cholesterol = Yes`: 15.35%
- `Male`: 10.55% vs `Female`: 6.33%

These variables should be strong baseline features and likely interact with each other.

## Age and BMI trends

- Positive rate rises sharply with age:
  - Age 18-29: 0.53%
  - Age 30-39: 1.18%
  - Age 40-49: 2.86%
  - Age 50-59: 6.10%
  - Age 60-69: 11.05%
  - Age 70-79: 17.46%
  - Age 80+: 23.05%
- Positive rate also rises with BMI:
  - BMI 18.5-25: 6.04%
  - BMI 25-30: 8.49%
  - BMI 30-35: 10.37%
  - BMI 35+: 11.19%

## Socioeconomic and health-status trends

- Worse self-reported health strongly increases risk:
  - `Excellent`: 1.94%
  - `Good`: 3.97%
  - `Fair`: 8.74%
  - `Poor`: 18.70%
  - `Very Poor`: 31.23%
- Lower income generally corresponds to higher positive rate.
- Lower education level also corresponds to higher positive rate.

## Train/test distribution shift

Several feature distributions differ between train and test:

- `Age` mean: train 54.66, test 57.72
- `Cholesterol Checked = Yes`: train 82.33%, test 96.29%
- `Health Care Coverage = Yes`: train 92.67%, test 95.17%
- `High Blood Pressure = Yes`: train 38.68%, test 43.04%

This means validation should be stratified and preferably robust to mild covariate shift.

## Data quality notes

- One income category appears as `($10,000 to less than $15,000` in both train and test. It looks like a label typo, but because it is consistent across files it can be treated as a valid category.
- There are repeated feature rows in train, so exact duplicate feature combinations exist. This is not automatically a problem, but validation must be row-based and stratified.

## Recommended next step

Build a reproducible baseline pipeline with:

1. Drop `ID`
2. Remove rows with missing target
3. Impute missing values
4. Encode categoricals safely
5. Use stratified cross-validation
6. Start with a tree-based model and a linear baseline

Reasonable first candidates:

- CatBoost or LightGBM if available
- RandomForest / HistGradientBoosting if working with built-in libraries only
- Logistic Regression after encoding categoricals
