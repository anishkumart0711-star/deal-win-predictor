"""Compare models, pick one by cross-validation, then test it once.

Run with: python -m deal_win.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from deal_win.data import generate_deals
from deal_win.features import FEATURES, TARGET, build_preprocessor, split_by_time

SEED = 42


def candidates() -> dict[str, object]:
    return {
        "Baseline (always the average)": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=15, n_jobs=-1, random_state=SEED
        ),
        "Hist gradient boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED
        ),
        "CatBoost": CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=4,
            random_seed=SEED,
            verbose=0,
            allow_writing_files=False,
        ),
    }


def make_pipeline(model: object) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def compare(train: pd.DataFrame) -> pd.DataFrame:
    """Cross-validate every candidate with folds that respect time order."""
    rows = []
    for name, model in candidates().items():
        scores = cross_validate(
            make_pipeline(model),
            train[FEATURES],
            train[TARGET].astype(int),
            cv=TimeSeriesSplit(n_splits=5),
            scoring={"auc": "roc_auc", "log_loss": "neg_log_loss", "brier": "neg_brier_score"},
        )
        rows.append(
            {
                "model": name,
                "cv_auc": scores["test_auc"].mean(),
                "cv_auc_std": scores["test_auc"].std(),
                "cv_log_loss": -scores["test_log_loss"].mean(),
                "cv_brier": -scores["test_brier"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("cv_log_loss").reset_index(drop=True)


def bootstrap_auc(y: np.ndarray, p: np.ndarray, rounds: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        scores.append(roc_auc_score(y[i], p[i]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def evaluate(test: pd.DataFrame, p: np.ndarray) -> dict:
    y = test[TARGET].astype(int).to_numpy()
    top = np.argsort(-p)[: len(p) // 5]
    observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    low, high = bootstrap_auc(y, p)
    return {
        "deals": len(y),
        "win_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)),
        "auc_95_low": low,
        "auc_95_high": high,
        "best_possible_auc": float(roc_auc_score(y, test["true_win_probability"])),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "top_20pct_win_rate": float(y[top].mean()),
        "calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()},
    }


def main() -> None:
    df = generate_deals()
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/deals.csv", index=False)
    train, test = split_by_time(df)

    comparison = compare(train)
    print(comparison.round(4).to_string(index=False))
    winner = comparison.loc[0, "model"]

    pipeline = make_pipeline(candidates()[winner]).fit(train[FEATURES], train[TARGET].astype(int))
    metrics = evaluate(test, pipeline.predict_proba(test[FEATURES])[:, 1])

    report = {
        "selected_model": winner,
        "train_deals": len(train),
        "train_period": [
            str(train["created_date"].min().date()),
            str(train["created_date"].max().date()),
        ],
        "test_period": [
            str(test["created_date"].min().date()),
            str(test["created_date"].max().date()),
        ],
        "comparison": comparison.to_dict(orient="records"),
        "test": metrics,
    }
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump(pipeline, "models/model.joblib", compress=3)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    shown = {k: round(v, 4) for k, v in metrics.items() if k != "calibration"}
    print(f"\nSelected: {winner}\nTest: {shown}")


if __name__ == "__main__":
    main()
