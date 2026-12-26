"""Feature lists and preprocessing shared by training, the app and the API."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["industry", "region", "deal_type", "lead_source"]
NUMERIC = [
    "deal_value_eur",
    "relationship_years",
    "competitors",
    "discount_pct",
    "decision_maker_engaged",
    "meetings_last_30d",
    "days_since_contact",
    "deal_age_days",
    "rep_experience_years",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "won"

LABELS = {
    "industry": "Industry",
    "region": "Region",
    "deal_type": "Deal type",
    "lead_source": "Lead source",
    "deal_value_eur": "Deal value (EUR)",
    "relationship_years": "Customer relationship (years)",
    "competitors": "Competitors",
    "discount_pct": "Discount (%)",
    "decision_maker_engaged": "Decision maker engaged",
    "meetings_last_30d": "Meetings in last 30 days",
    "days_since_contact": "Days since last contact",
    "deal_age_days": "Deal age (days)",
    "rep_experience_years": "Sales rep experience (years)",
}


def build_preprocessor() -> ColumnTransformer:
    """Impute, scale and one-hot encode. Fitted on training folds only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def split_by_time(df: pd.DataFrame, test_share: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on older closed deals and test on the newest ones."""
    closed = df[df[TARGET].notna()].sort_values("created_date", kind="stable")
    cut = closed["created_date"].iloc[int(len(closed) * (1 - test_share))]
    return closed[closed["created_date"] < cut], closed[closed["created_date"] >= cut]
