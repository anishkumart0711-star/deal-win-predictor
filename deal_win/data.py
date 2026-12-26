"""Generate a synthetic CRM dataset.

Everything here is invented. No real company, customer or deal is represented.
Because we write the rules that decide who wins, we also know the *true* win
probability of each deal. It is kept in a separate column so the evaluation can
show how close a model gets to the best possible score. It is never a feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INDUSTRIES = ["Manufacturing", "Healthcare", "Retail", "Energy", "Public sector"]
REGIONS = ["Europe", "North America", "Asia Pacific"]
DEAL_TYPES = ["New customer", "Expansion", "Renewal"]
LEAD_SOURCES = ["Referral", "Inbound", "Event", "Outbound"]

OPEN_SHARE_DAYS = 45  # deals created in the last 45 days are still open


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_deals(n: int = 12_000, seed: int = 42) -> pd.DataFrame:
    """Return `n` deals, oldest first. The most recent ones have no outcome yet."""
    rng = np.random.default_rng(seed)

    created = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 3 * 365, n)), unit="D"
    )
    industry = rng.choice(INDUSTRIES, n, p=[0.28, 0.20, 0.22, 0.14, 0.16])
    region = rng.choice(REGIONS, n, p=[0.45, 0.33, 0.22])
    deal_type = rng.choice(DEAL_TYPES, n, p=[0.55, 0.28, 0.17])
    lead_source = rng.choice(LEAD_SOURCES, n, p=[0.18, 0.32, 0.17, 0.33])

    value = np.exp(rng.normal(10.9, 0.95, n)).clip(3_000, 2_000_000).round(-2)
    is_new = deal_type == "New customer"
    relationship = np.where(is_new, 0.0, rng.gamma(2.2, 1.7, n)).round(1)
    competitors = rng.poisson(np.where(deal_type == "Renewal", 0.6, 1.8)).clip(0, 6)
    discount = (rng.beta(1.6, 6.5, n) * 50 + competitors * 0.9).clip(0, 45).round(1)
    sponsor = rng.random(n) < np.where(is_new, 0.42, 0.68)
    meetings = rng.poisson(1.4 + 1.6 * sponsor).clip(0, 12)
    silent_days = rng.gamma(1.6, 9 / (1 + 0.35 * meetings), n).clip(0, 90).round()
    age_days = rng.gamma(2.6, 26, n).clip(3, 320).round()
    rep_years = rng.gamma(2.4, 2.1, n).clip(0, 25).round(1)

    # The hidden rules that decide the outcome.
    score = (
        -1.0
        + np.select([deal_type == "Expansion", deal_type == "Renewal"], [0.45, 1.25], 0)
        + pd.Series(lead_source)
        .map({"Referral": 0.55, "Inbound": 0.2, "Event": 0.0, "Outbound": -0.35})
        .to_numpy()
        + pd.Series(industry)
        .map(
            {
                "Manufacturing": 0.15,
                "Healthcare": 0.1,
                "Retail": 0.0,
                "Energy": -0.05,
                "Public sector": -0.3,
            }
        )
        .to_numpy()
        - 0.42 * competitors
        + 0.95 * sponsor
        + 0.24 * np.minimum(meetings, 5)  # more meetings help, up to a point
        - 0.035 * silent_days
        - 0.32 * (np.log(value) - 10.9)
        + 0.05 * np.minimum(rep_years, 8)
        + 0.05 * np.minimum(relationship, 8)
        # A discount helps against competitors, but large ones signal trouble.
        + 0.035 * discount * (competitors >= 2)
        - 0.07 * np.maximum(discount - 18, 0)
        # Old deals only go stale when no decision maker is involved.
        - 0.012 * np.maximum(age_days - 60, 0) * (~sponsor)
    )
    true_p = _sigmoid(score)
    won = rng.random(n) < true_p

    df = pd.DataFrame(
        {
            "deal_id": [f"D{i:05d}" for i in range(1, n + 1)],
            "created_date": created,
            "industry": industry,
            "region": region,
            "deal_type": deal_type,
            "lead_source": lead_source,
            "deal_value_eur": value,
            "relationship_years": relationship,
            "competitors": competitors,
            "discount_pct": discount,
            "decision_maker_engaged": sponsor.astype(int),
            "meetings_last_30d": meetings,
            "days_since_contact": silent_days,
            "deal_age_days": age_days,
            "rep_experience_years": rep_years,
            "won": won.astype(float),
            "true_win_probability": true_p.round(4),
        }
    )

    # Real CRM data has gaps, so remove some values at random.
    for column, share in {"competitors": 0.08, "rep_experience_years": 0.04}.items():
        df.loc[rng.random(n) < share, column] = np.nan

    cutoff = df["created_date"].max() - pd.Timedelta(days=OPEN_SHARE_DAYS)
    df.loc[df["created_date"] > cutoff, "won"] = np.nan
    return df


def main() -> None:
    path = Path("data/deals.csv")
    path.parent.mkdir(exist_ok=True)
    df = generate_deals()
    df.to_csv(path, index=False)
    closed = df["won"].notna()
    print(f"Wrote {path}: {closed.sum():,} closed and {(~closed).sum():,} open deals")
    print(f"Win rate of closed deals: {df['won'].mean():.1%}")


if __name__ == "__main__":
    main()
