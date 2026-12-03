import argparse
from pathlib import Path

import joblib
import pandas as pd

from train import prepare_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    raw = pd.read_csv(args.input)
    missing = set(bundle["features"]) - set(raw.columns)
    if missing:
        parser.error(f"Missing required columns: {', '.join(sorted(missing))}")
    features = prepare_features(raw).loc[:, bundle["features"]]
    scores = bundle["model"].predict_proba(features)[:, 1]
    result = pd.DataFrame({"churn_score": scores, "flag_for_review": scores >= bundle["threshold"]})
    if "customerID" in raw:
        result.insert(0, "customerID", raw["customerID"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result)} customers: {args.output}")
