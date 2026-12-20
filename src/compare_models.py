import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import DATA_PATH, FEATURE_COLUMNS, load_data, make_features


ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "model_comparison.json"
HORIZONS = (1, 4, 12, 24)
TEST_SIZE = 600
N_SPLITS = 5


def model_factories() -> dict:
    return {
        "logreg_balanced": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=42
            ),
        ),
        "logreg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=250,
            max_depth=4,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient": lambda: HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def compare_models(path: Path = DATA_PATH) -> dict:
    raw = load_data(path)
    comparisons = []

    for horizon in HORIZONS:
        frame = make_features(raw).drop(
            columns=["forward_log_return", "target_up"]
        )
        target = pd.DataFrame(
            {
                "Datetime": raw["Datetime"],
                "forward_log_return": np.log(
                    raw["Close"].shift(-horizon) / raw["Close"]
                ),
            }
        )
        frame = (
            frame.merge(target, on="Datetime", how="inner")
            .dropna()
            .reset_index(drop=True)
        )
        frame["target_up"] = (frame["forward_log_return"] > 0).astype(int)
        splitter = TimeSeriesSplit(
            n_splits=N_SPLITS, test_size=TEST_SIZE, gap=horizon
        )
        for name, factory in model_factories().items():
            fold_results = []
            for fold, (train_idx, test_idx) in enumerate(
                splitter.split(frame), start=1
            ):
                train = frame.iloc[train_idx]
                test = frame.iloc[test_idx]
                model = factory()
                model.fit(train.loc[:, FEATURE_COLUMNS], train["target_up"])
                probabilities = model.predict_proba(
                    test.loc[:, FEATURE_COLUMNS]
                )[:, 1]
                predictions = probabilities >= 0.5
                fold_results.append(
                    {
                        "fold": fold,
                        "train_rows": int(len(train)),
                        "test_rows": int(len(test)),
                        "roc_auc": float(
                            roc_auc_score(test["target_up"], probabilities)
                        ),
                        "accuracy": float(
                            accuracy_score(test["target_up"], predictions)
                        ),
                    }
                )

            comparisons.append(
                {
                    "model": name,
                    "horizon_bars": horizon,
                    "mean_roc_auc": float(
                        sum(item["roc_auc"] for item in fold_results) / N_SPLITS
                    ),
                    "min_fold_roc_auc": min(
                        item["roc_auc"] for item in fold_results
                    ),
                    "max_fold_roc_auc": max(
                        item["roc_auc"] for item in fold_results
                    ),
                    "mean_accuracy": float(
                        sum(item["accuracy"] for item in fold_results) / N_SPLITS
                    ),
                    "folds": fold_results,
                }
            )

    comparisons.sort(key=lambda result: result["mean_roc_auc"], reverse=True)
    comparison_summaries = [
        {key: value for key, value in result.items() if key != "folds"}
        for result in comparisons
    ]
    return {
        "method": (
            "Exploratory model comparison using five expanding chronological "
            "folds, 600 test observations per fold, and a horizon-sized gap."
        ),
        "dataset_source_commit": "9bb02beaa8b9af82c59275e58ccc9a3cac2f757d",
        "horizons_in_bars": list(HORIZONS),
        "candidate_models": list(model_factories()),
        "comparisons": comparison_summaries,
        "top_candidate": comparisons[0],
        "caveat": (
            "The top candidate was selected from these same folds, so its score "
            "is exploratory and may be optimistic. It is not an untouched "
            "holdout result and does not establish a profitable strategy."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare classifiers with expanding walk-forward validation."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    results = compare_models(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["top_candidate"], indent=2))


if __name__ == "__main__":
    main()
