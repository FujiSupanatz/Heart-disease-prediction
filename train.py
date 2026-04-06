import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, fbeta_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
ID_COL = "ID"
TARGET_COL = "History of HeartDisease or Attack"

SEED = 42
N_FOLDS = 5
BLEND_ALPHA = 0.80

AGE_BINS = [0, 30, 40, 50, 60, 70, 80, 120]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]

CATBOOST_PARAMS = dict(
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=10,
    loss_function="Logloss",
    eval_metric="AUC",
    auto_class_weights="Balanced",
    bootstrap_type="Bernoulli",
    subsample=0.8,
    random_seed=SEED,
    verbose=200,
    early_stopping_rounds=100,
)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Body Mass Index_missing"] = df["Body Mass Index"].isna().astype(int)
    df["Told High Cholesterol_missing"] = df["Told High Cholesterol"].isna().astype(int)

    df["risk_count"] = (
        (df["High Blood Pressure"] == "Yes").astype(int)
        + (df["Told High Cholesterol"] == "Yes").astype(int)
        + (df["Diagnosed Stroke"] == "Yes").astype(int)
        + (df["Diagnosed Diabetes"] == "Yes").astype(int)
        + (df["Difficulty Walking"] == "Yes").astype(int)
    )
    df["poor_health_flag"] = df["General Health"].isin(["Poor", "Very Poor"]).astype(int)
    df["low_income_flag"] = df["Income Level"].isin(
        [
            "Less than $10,000",
            "($10,000 to less than $15,000",
            "$15,000 to less than $20,000",
            "$20,000 to less than $25,000",
        ]
    ).astype(int)

    df["Age Band"] = pd.cut(
        df["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    ).astype(str)

    df["BP_x_Cholesterol"] = (
        df["High Blood Pressure"].fillna("Missing")
        + "_"
        + df["Told High Cholesterol"].fillna("Missing")
    )
    df["Diabetes_x_Stroke"] = (
        df["Diagnosed Diabetes"].fillna("Missing")
        + "_"
        + df["Diagnosed Stroke"].fillna("Missing")
    )
    df["Activity_x_Walking"] = (
        df["Leisure Physical Activity"].fillna("Missing")
        + "_"
        + df["Difficulty Walking"].fillna("Missing")
    )
    df["Sex_x_AgeBand"] = df["Sex"].fillna("Missing") + "_" + df["Age Band"]
    df["Health_x_AgeBand"] = df["General Health"].fillna("Missing") + "_" + df["Age Band"]

    return df


def prepare_catboost_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    train_df = train_df.copy()
    test_df = test_df.copy()

    numeric_cols = train_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in train_df.columns if col not in numeric_cols]

    for col in numeric_cols:
        median_value = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_value)
        test_df[col] = test_df[col].fillna(median_value)

    for col in categorical_cols:
        train_df[col] = train_df[col].fillna("Missing").astype(str)
        test_df[col] = test_df[col].fillna("Missing").astype(str)

    cat_feature_indices = [train_df.columns.get_loc(col) for col in categorical_cols]
    return train_df, test_df, numeric_cols, categorical_cols, cat_feature_indices


def build_logistic_pipeline(numeric_cols, categorical_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=0.5,
                ),
            ),
        ]
    )


def evaluate_thresholds(y_true, preds):
    rows = []
    for threshold in np.arange(0.45, 0.66, 0.01):
        labels = (preds >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(round(threshold, 2)),
                "f1": f1_score(y_true, labels),
                "f2": fbeta_score(y_true, labels, beta=2),
                "positive_rate": labels.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["f2", "f1"], ascending=False)


def save_submission(ids, probs, threshold, path):
    labels = np.where(probs >= threshold, "Yes", "No")
    submission = pd.DataFrame({ID_COL: ids, TARGET_COL: labels})
    submission.to_csv(path, index=False)
    return labels


print("Loading data...")
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
test_ids = test[ID_COL].copy()

print(f"train raw shape: {train.shape}")
print(f"test raw shape:  {test.shape}")

train = train.dropna(subset=[TARGET_COL])
train = train[train[TARGET_COL].isin(["Yes", "No"])].copy()
train[TARGET_COL] = train[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

y = train[TARGET_COL].to_numpy()
X_train = train.drop(columns=[ID_COL, TARGET_COL])
X_test = test.drop(columns=[ID_COL])

X_train = add_features(X_train)
X_test = add_features(X_test)

age_band_for_strat = X_train["Age Band"].astype(str)
strat_key = y.astype(str) + "_" + age_band_for_strat.to_numpy()

X_train_cat, X_test_cat, numeric_cols, categorical_cols, cat_feature_indices = prepare_catboost_data(
    X_train, X_test
)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

cat_oof = np.zeros(len(X_train_cat), dtype=np.float64)
log_oof = np.zeros(len(X_train_cat), dtype=np.float64)
cat_test = np.zeros(len(X_test_cat), dtype=np.float64)
log_test = np.zeros(len(X_test_cat), dtype=np.float64)

print(f"Training with {N_FOLDS}-fold CV...")
print(f"feature count: {X_train_cat.shape[1]} ({len(categorical_cols)} categorical)")

for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train_cat, strat_key), start=1):
    print(f"\n{'=' * 18} Fold {fold}/{N_FOLDS} {'=' * 18}")

    X_tr = X_train_cat.iloc[train_idx]
    X_va = X_train_cat.iloc[valid_idx]
    y_tr = y[train_idx]
    y_va = y[valid_idx]

    cat_model = CatBoostClassifier(**CATBOOST_PARAMS)
    cat_model.fit(
        Pool(X_tr, y_tr, cat_features=cat_feature_indices),
        eval_set=Pool(X_va, y_va, cat_features=cat_feature_indices),
    )

    cat_oof[valid_idx] = cat_model.predict_proba(X_va)[:, 1]
    cat_test += cat_model.predict_proba(X_test_cat)[:, 1] / N_FOLDS

    logistic_model = build_logistic_pipeline(numeric_cols, categorical_cols)
    logistic_model.fit(X_train.iloc[train_idx], y_tr)
    log_oof[valid_idx] = logistic_model.predict_proba(X_train.iloc[valid_idx])[:, 1]
    log_test += logistic_model.predict_proba(X_test)[:, 1] / N_FOLDS

    fold_blend = BLEND_ALPHA * cat_oof[valid_idx] + (1.0 - BLEND_ALPHA) * log_oof[valid_idx]
    fold_auc = roc_auc_score(y_va, fold_blend)
    print(f"Fold blended ROC-AUC: {fold_auc:.6f}")

blend_oof = BLEND_ALPHA * cat_oof + (1.0 - BLEND_ALPHA) * log_oof
blend_test = BLEND_ALPHA * cat_test + (1.0 - BLEND_ALPHA) * log_test

oof_auc = roc_auc_score(y, blend_oof)
threshold_scores = evaluate_thresholds(y, blend_oof)
best_row = threshold_scores.iloc[0]
best_threshold = float(best_row["threshold"])

print("\nOverall blended ROC-AUC:", f"{oof_auc:.6f}")
print(
    "Best OOF threshold:",
    f"{best_threshold:.2f}",
    "| F2:",
    f"{best_row['f2']:.6f}",
    "| F1:",
    f"{best_row['f1']:.6f}",
    "| positive rate:",
    f"{best_row['positive_rate']:.2%}",
)

pd.DataFrame(
    {
        ID_COL: train[ID_COL].values,
        "target": y,
        "catboost_proba": cat_oof,
        "logistic_proba": log_oof,
        "blend_proba": blend_oof,
    }
).to_csv("oof_predictions.csv", index=False)

pd.DataFrame(
    {
        ID_COL: test_ids,
        "catboost_proba": cat_test,
        "logistic_proba": log_test,
        "blend_proba": blend_test,
    }
).to_csv("test_probabilities.csv", index=False)

threshold_scores.head(15).to_csv("threshold_search.csv", index=False)

primary_labels = save_submission(test_ids, blend_test, best_threshold, "submission.csv")
primary_yes = int((primary_labels == "Yes").sum())
print(
    f"Saved submission.csv with threshold {best_threshold:.2f} "
    f"and predicted positive rate {primary_yes / len(primary_labels):.2%}"
)

candidate_thresholds = sorted(
    set(
        [
            round(best_threshold - 0.02, 2),
            round(best_threshold - 0.01, 2),
            round(best_threshold, 2),
            round(best_threshold + 0.01, 2),
            round(best_threshold + 0.02, 2),
        ]
    )
)

for threshold in candidate_thresholds:
    if threshold <= 0 or threshold >= 1:
        continue
    filename = f"submission_thr_{threshold:.2f}.csv"
    labels = save_submission(test_ids, blend_test, threshold, filename)
    positive_rate = (labels == "Yes").mean()
    print(f"Saved {filename} | positive rate: {positive_rate:.2%}")
