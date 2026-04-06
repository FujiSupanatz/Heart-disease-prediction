import csv
import math
from collections import Counter, defaultdict


TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
ID_COL = "ID"
TARGET_COL = "History of HeartDisease or Attack"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def is_missing(value):
    return value is None or value == ""


def try_float(value):
    try:
        return float(value)
    except Exception:
        return None


def positive_rate(rows):
    if not rows:
        return 0.0
    positives = sum(1 for row in rows if row[TARGET_COL] == "Yes")
    return positives / len(rows)


def summarize_missing(rows, columns):
    counts = Counter()
    for row in rows:
        for col in columns:
            if is_missing(row[col]):
                counts[col] += 1
    return counts


def summarize_numeric(rows, columns):
    stats = {}
    for col in columns:
        values = [try_float(row[col]) for row in rows if not is_missing(row[col])]
        values = [value for value in values if value is not None]
        if not values:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        stats[col] = {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "mean": mean,
            "std": math.sqrt(variance),
        }
    return stats


def summarize_categorical(rows, columns, top_k=10):
    stats = {}
    for col in columns:
        counter = Counter(row[col] for row in rows if not is_missing(row[col]))
        stats[col] = counter.most_common(top_k)
    return stats


def profile_target_relationship(rows, feature_cols):
    relationship = {}
    for col in feature_cols:
        if col in {ID_COL, TARGET_COL, "Body Mass Index", "Age"}:
            continue
        counts = defaultdict(lambda: [0, 0])
        for row in rows:
            value = row[col]
            if is_missing(value):
                continue
            counts[value][0] += 1
            counts[value][1] += row[TARGET_COL] == "Yes"
        relationship[col] = {
            value: {
                "count": total,
                "positive_rate": positives / total if total else 0.0,
            }
            for value, (total, positives) in counts.items()
        }
    return relationship


def print_dataset_overview(train_rows, test_rows):
    labeled_rows = [row for row in train_rows if row[TARGET_COL] in {"Yes", "No"}]
    missing_target_rows = [row for row in train_rows if row[TARGET_COL] == ""]
    feature_cols = [col for col in train_rows[0].keys() if col not in {ID_COL, TARGET_COL}]

    print("DATASET OVERVIEW")
    print(f"train rows: {len(train_rows):,}")
    print(f"train labeled rows: {len(labeled_rows):,}")
    print(f"train rows with missing target: {len(missing_target_rows):,}")
    print(f"test rows: {len(test_rows):,}")
    print(f"feature count: {len(feature_cols):,}")
    print()

    target_counts = Counter(row[TARGET_COL] for row in labeled_rows)
    print("TARGET DISTRIBUTION")
    for label in ["No", "Yes"]:
        count = target_counts[label]
        print(f"{label}: {count:,} ({count / len(labeled_rows):.2%})")
    print()

    print("MISSING VALUES IN TRAIN")
    missing = summarize_missing(train_rows, train_rows[0].keys())
    for col in train_rows[0].keys():
        count = missing[col]
        if count:
            print(f"{col}: {count:,} ({count / len(train_rows):.2%})")
    print()

    numeric_cols = ["Body Mass Index", "Age"]
    numeric_stats = summarize_numeric(labeled_rows, numeric_cols)
    print("NUMERIC FEATURES")
    for col in numeric_cols:
        stats = numeric_stats[col]
        print(
            f"{col}: min={stats['min']:.2f}, max={stats['max']:.2f}, "
            f"mean={stats['mean']:.2f}, std={stats['std']:.2f}"
        )
    print()

    print("TOP CATEGORICAL LEVELS")
    categorical_cols = [col for col in feature_cols if col not in numeric_cols]
    categorical_stats = summarize_categorical(labeled_rows, categorical_cols)
    for col in categorical_cols:
        print(f"{col}: {categorical_stats[col]}")
    print()

    print("POSITIVE RATE BY KEY FEATURES")
    relationships = profile_target_relationship(labeled_rows, feature_cols)
    for col in [
        "High Blood Pressure",
        "Told High Cholesterol",
        "Diagnosed Stroke",
        "Diagnosed Diabetes",
        "General Health",
        "Difficulty Walking",
        "Sex",
        "Education Level",
        "Income Level",
    ]:
        print(col)
        for value, stats in sorted(
            relationships[col].items(),
            key=lambda item: item[1]["positive_rate"],
            reverse=True,
        ):
            print(
                f"  {value}: count={stats['count']:,}, "
                f"positive_rate={stats['positive_rate']:.2%}"
            )
    print()

    print("POSITIVE RATE BY AGE BAND")
    for lower, upper in [(18, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 79), (80, 120)]:
        rows = [row for row in labeled_rows if lower <= int(row["Age"]) <= upper]
        print(f"{lower}-{upper}: {len(rows):,} rows, positive_rate={positive_rate(rows):.2%}")
    print()

    print("POSITIVE RATE BY BMI BAND")
    bmi_bands = [(0, 18.5), (18.5, 25), (25, 30), (30, 35), (35, 100)]
    for lower, upper in bmi_bands:
        rows = [
            row
            for row in labeled_rows
            if not is_missing(row["Body Mass Index"])
            and lower <= float(row["Body Mass Index"]) < upper
        ]
        print(f"{lower}-{upper}: {len(rows):,} rows, positive_rate={positive_rate(rows):.2%}")
    missing_bmi_rows = [row for row in labeled_rows if is_missing(row["Body Mass Index"])]
    print(
        f"missing BMI: {len(missing_bmi_rows):,} rows, "
        f"positive_rate={positive_rate(missing_bmi_rows):.2%}"
    )
    print()

    print("TRAIN VS TEST SHIFT")
    binary_cols = [
        col for col in categorical_cols
        if len({row[col] for row in labeled_rows if not is_missing(row[col])}) == 2
    ]
    for col in binary_cols:
        train_counts = Counter(row[col] for row in labeled_rows if not is_missing(row[col]))
        test_counts = Counter(row[col] for row in test_rows if not is_missing(row[col]))
        train_total = sum(train_counts.values())
        test_total = sum(test_counts.values())
        details = []
        for value in sorted(set(train_counts) | set(test_counts)):
            details.append(
                f"{value}: train={train_counts[value] / train_total:.2%}, "
                f"test={test_counts[value] / test_total:.2%}"
            )
        print(f"{col}: " + " | ".join(details))


if __name__ == "__main__":
    train_rows = read_csv(TRAIN_PATH)
    test_rows = read_csv(TEST_PATH)
    print_dataset_overview(train_rows, test_rows)
