"""Evaluate an anomaly classifier against rule-derived proxy labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["load_lag_24", "load_lag_48", "roll_mean_24", "roll_std_24", "hour", "dayofweek", "yhat"]


def load_examples(output_dir, country):
    anomalies = pd.read_csv(output_dir / f"{country}_anomalies.csv")
    anomalies["timestamp"] = pd.to_datetime(anomalies["timestamp"], utc=True)
    has_interval = anomalies[["lo", "hi"]].notna().all(axis=1)
    in_interval = anomalies["y_true"].between(anomalies["lo"], anomalies["hi"]) & has_interval
    z = anomalies["z_resid"].abs()
    positive = (z >= 3.5) | (has_interval & ~in_interval & (z >= 2.5))
    negative = in_interval & (z < 1)
    anomalies = anomalies.loc[positive | negative, ["timestamp", "yhat"]].copy()
    anomalies["proxy_label"] = positive.loc[anomalies.index].astype(int)
    anomalies["country"] = country

    history = pd.read_csv(output_dir / f"{country}_cleaned.csv", usecols=["timestamp", "load"])
    history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
    load = history.set_index("timestamp")["load"].sort_index().asfreq("h")
    past = load.shift()
    historical_features = pd.DataFrame({
        "load_lag_24": load.shift(24),
        "load_lag_48": load.shift(48),
        "roll_mean_24": past.rolling(24).mean(),
        "roll_std_24": past.rolling(24).std(),
    })
    examples = anomalies.join(historical_features, on="timestamp", validate="many_to_one")
    examples["hour"] = examples["timestamp"].dt.hour
    examples["dayofweek"] = examples["timestamp"].dt.day_of_week
    return examples.dropna(subset=FEATURES)


def evaluate_classifier(examples):
    times = pd.Index(examples["timestamp"].unique()).sort_values()
    if len(times) < 5:
        raise ValueError("At least five distinct labeled hours are required.")
    train_cutoff, test_cutoff = times[int(len(times) * .6)], times[int(len(times) * .8)]
    train = examples[examples["timestamp"] < train_cutoff]
    validation = examples[examples["timestamp"].between(train_cutoff, test_cutoff, inclusive="left")]
    test = examples[examples["timestamp"] >= test_cutoff]
    for split, rows in (("training", train), ("validation", validation), ("test", test)):
        if rows["proxy_label"].nunique() != 2:
            raise ValueError(f"The chronological {split} split needs both label classes.")

    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(train[FEATURES], train["proxy_label"])
    validation_scores = model.predict_proba(validation[FEATURES])[:, 1]
    precision, recall, thresholds = precision_recall_curve(validation["proxy_label"], validation_scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])

    labels = test["proxy_label"]
    scores = model.predict_proba(test[FEATURES])[:, 1]
    predictions = scores >= threshold
    return {
        "label_source": "Forecast residual and prediction interval rules",
        "validation_start_utc": train_cutoff.isoformat(),
        "test_start_utc": test_cutoff.isoformat(),
        "training_examples": len(train),
        "validation_examples": len(validation),
        "test_examples": len(test),
        "test_positives": int(labels.sum()),
        "test_positive_rate": float(labels.mean()),
        "test_average_precision": float(average_precision_score(labels, scores)),
        "validation_threshold_at_best_f1": threshold,
        "test_precision": float(precision_score(labels, predictions, zero_division=0)),
        "test_recall": float(recall_score(labels, predictions, zero_division=0)),
        "test_f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = args.config.parent / config["data"]["output_dir"]
    examples = pd.concat([load_examples(output_dir, country) for country in config["countries"]])
    results = evaluate_classifier(examples)
    report = args.report or output_dir / "anomaly_ml_eval.json"
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
