"""Step 2: compare a baseline and two models, then evaluate one held-out test set."""

import json
from typing import Any

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import CATEGORICAL, FEATURES, MODEL_PATH, NUMERIC, REPORT_PATH, TARGET, load_data


def metrics(y_true, scores, threshold: float) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    df = load_data()
    # The row order (UID order in UCI's file) is a rough process sequence.
    # We do not randomize neighboring measurements across the partitions.
    n = len(df)
    first, second = int(n * 0.6), int(n * 0.8)
    if first < 1 or second >= n:
        raise ValueError("Need enough rows for train/validation/test partitions")
    train, val, test = df.iloc[:first], df.iloc[first:second], df.iloc[second:]
    if any(part[TARGET].nunique() != 2 for part in (train, val, test)):
        raise ValueError("Each partition needs both failure and non-failure examples")
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    preprocessing = ColumnTransformer([
        ("num", Pipeline([
            ("missing", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("category", Pipeline([
            ("missing", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    candidates = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline([
            ("prepare", preprocessing),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("prepare", preprocessing),
            ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                            class_weight="balanced_subsample", random_state=42,
                                            n_jobs=-1)),
        ]),
    }
    validation = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        scores = model.predict_proba(X_val)[:, 1]
        validation[name] = metrics(y_val, scores, threshold=0.5)

    # Pick using validation only. Test is untouched until the choice is frozen.
    chosen = max(("logistic_regression", "random_forest"),
                 key=lambda name: validation[name]["average_precision"])
    threshold = 0.5  # A teaching default, not a cost-optimized maintenance policy.
    test_scores = fitted[chosen].predict_proba(X_test)[:, 1]
    report = {
        "dataset_rows": n,
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "failure_rates": {name: float(part[TARGET].mean()) for name, part in
                          (("train", train), ("validation", val), ("test", test))},
        "features": FEATURES,
        "selection_metric": "validation average precision",
        "chosen_model": chosen,
        "threshold": threshold,
        "validation": validation,
        "test": metrics(y_test, test_scores, threshold),
    }
    for path in (MODEL_PATH, REPORT_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fitted[chosen], "threshold": threshold, "features": FEATURES}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved model to {MODEL_PATH} and evaluation to {REPORT_PATH}")


if __name__ == "__main__":
    main()
