import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, average_precision_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
SEED = 42


def prepare_features(frame):
    features = frame.drop(columns=["Churn", "customerID"], errors="ignore").copy()
    for column in NUMERIC:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    return features


def train(data_path, output):
    data = pd.read_csv(data_path)
    labels = data["Churn"].map({"No": 0, "Yes": 1})
    if labels.isna().any() or data["customerID"].isna().any() or not data["customerID"].is_unique:
        raise ValueError("Expected Yes/No churn labels and unique customer IDs.")
    features = prepare_features(data)
    categorical = features.columns.difference(NUMERIC).tolist()
    development, test, y_dev, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    fit, validation, y_fit, y_val = train_test_split(
        development, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )
    estimators = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, random_state=SEED, n_jobs=-1
        ),
    }
    models, validation_ap = {}, {}
    for name, estimator in estimators.items():
        preprocessing = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("categorical", make_pipeline(
                SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
            ), categorical),
        ])
        model = make_pipeline(preprocessing, estimator).fit(fit, y_fit)
        models[name] = model
        validation_ap[name] = float(average_precision_score(y_val, model.predict_proba(validation)[:, 1]))

    selected = max(("logistic_regression", "random_forest"), key=validation_ap.get)
    model = models[selected]
    precision, recall, thresholds = precision_recall_curve(y_val, model.predict_proba(validation)[:, 1])
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1_values)])

    scores = model.predict_proba(test)[:, 1]
    predicted = scores >= threshold
    # Stable ID tie-breaking keeps the outreach list reproducible.
    ranked = pd.DataFrame({"id": data.loc[test.index, "customerID"], "score": scores, "churn": y_test})
    top = ranked.sort_values(["score", "id"], ascending=[False, True]).head(int(len(test) * 0.2))
    metrics = {
        "customers": len(data),
        "split_sizes": {"train": len(fit), "validation": len(validation), "test": len(test)},
        "validation_average_precision": validation_ap,
        "selected_model": selected,
        "validation_f1_threshold": threshold,
        "test": {
            "churn_rate": float(y_test.mean()),
            "average_precision": float(average_precision_score(y_test, scores)),
            "roc_auc": float(roc_auc_score(y_test, scores)),
            "precision": float(precision_score(y_test, predicted, zero_division=0)),
            "recall": float(recall_score(y_test, predicted)),
            "f1": float(f1_score(y_test, predicted)),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
            "top_20_percent": {
                "customers_contacted": len(top),
                "churners_found": int(top["churn"].sum()),
                "precision": float(top["churn"].mean()),
                "recall": float(top["churn"].sum() / y_test.sum()),
                "lift_over_random": float(top["churn"].mean() / y_test.mean()),
            },
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": features.columns.tolist()},
                output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axes[0], name=selected)
    axes[0].axhline(y_test.mean(), linestyle="--", color="gray", label="Class prevalence")
    axes[0].legend()
    ConfusionMatrixDisplay.from_predictions(
        y_test, predicted, ax=axes[1], display_labels=["Stay", "Churn"], colorbar=False
    )
    axes[1].set_title(f"Validation threshold = {threshold:.3f}")
    figure.savefig(output / "evaluation.png", dpi=150)
    plt.close(figure)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/telco.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    train(args.data, args.output)
