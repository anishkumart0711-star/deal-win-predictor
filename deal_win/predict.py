"""Score deals and explain the scores in plain language."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from deal_win.features import CATEGORICAL, FEATURES, LABELS, split_by_time

ROOT = Path(__file__).resolve().parent.parent
HIGH, LOW = 0.65, 0.35


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    return joblib.load(ROOT / "models" / "model.joblib")


@lru_cache(maxsize=1)
def load_deals() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "deals.csv", parse_dates=["created_date"])


def win_probability(deals: pd.DataFrame) -> np.ndarray:
    return load_model().predict_proba(deals[FEATURES])[:, 1]


def band(probability: float) -> str:
    if probability >= HIGH:
        return "High"
    return "Medium" if probability >= LOW else "Low"


class DealExplainer:
    """SHAP values in probability points, one per original column.

    The permutation explainer only needs a predict function, so it keeps working
    whichever model wins the comparison. It handles numbers only, so categories
    are turned into codes here and back into text before scoring.
    """

    def __init__(self, background_size: int = 500, seed: int = 0) -> None:
        train, _ = split_by_time(load_deals())
        background = train[FEATURES].sample(background_size, random_state=seed)
        self.levels = {c: sorted(train[c].unique()) for c in CATEGORICAL}
        self.explainer = shap.PermutationExplainer(
            self._predict, shap.maskers.Independent(self._encode(background)), seed=seed
        )

    def _encode(self, deals: pd.DataFrame) -> np.ndarray:
        coded = deals[FEATURES].copy()
        for column, levels in self.levels.items():
            coded[column] = coded[column].map({v: i for i, v in enumerate(levels)})
        return coded.to_numpy(dtype=float)

    def _predict(self, coded: np.ndarray) -> np.ndarray:
        deals = pd.DataFrame(coded, columns=FEATURES)
        for column, levels in self.levels.items():
            deals[column] = deals[column].astype(int).map(dict(enumerate(levels)))
        return win_probability(deals)

    def explain(self, deals: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Return the average prediction and one row of contributions per deal."""
        result = self.explainer(self._encode(deals), silent=True)
        values = pd.DataFrame(result.values, columns=FEATURES, index=deals.index)
        return float(np.ravel(result.base_values)[0]), values


@lru_cache(maxsize=1)
def get_explainer() -> DealExplainer:
    return DealExplainer()


def describe(deal: pd.Series, feature: str) -> str:
    """Readable text such as 'Competitors: 3'."""
    value = deal[feature]
    if pd.isna(value):
        text = "not recorded"
    elif feature == "decision_maker_engaged":
        text = "yes" if value else "no"
    elif feature in CATEGORICAL:
        text = str(value)
    else:
        text = f"{value:,.1f}".rstrip("0").rstrip(".")
    return f"{LABELS[feature]}: {text}"
