"""REST API. Run with: uvicorn api:app --reload"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from deal_win.predict import band, describe, get_explainer, win_probability

app = FastAPI(
    title="Deal win predictor",
    description="Demo model trained on synthetic CRM data. Not for real sales decisions.",
)


class Deal(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "industry": "Manufacturing",
                "region": "Europe",
                "deal_type": "New customer",
                "lead_source": "Referral",
                "deal_value_eur": 60000,
                "relationship_years": 0,
                "competitors": 2,
                "discount_pct": 10,
                "decision_maker_engaged": True,
                "meetings_last_30d": 3,
                "days_since_contact": 5,
                "deal_age_days": 45,
                "rep_experience_years": 4,
            }
        },
    )

    industry: Literal["Manufacturing", "Healthcare", "Retail", "Energy", "Public sector"]
    region: Literal["Europe", "North America", "Asia Pacific"]
    deal_type: Literal["New customer", "Expansion", "Renewal"]
    lead_source: Literal["Referral", "Inbound", "Event", "Outbound"]
    deal_value_eur: float = Field(gt=0, le=2_000_000)
    relationship_years: float = Field(ge=0, le=50)
    competitors: int | None = Field(default=None, ge=0, le=20)
    discount_pct: float = Field(ge=0, le=100)
    decision_maker_engaged: bool
    meetings_last_30d: int = Field(ge=0, le=60)
    days_since_contact: int = Field(ge=0, le=365)
    deal_age_days: int = Field(ge=0, le=2000)
    rep_experience_years: float | None = Field(default=None, ge=0, le=50)


class Reason(BaseModel):
    factor: str
    effect_points: float = Field(description="Change in win probability, in percentage points")


class Prediction(BaseModel):
    win_probability: float
    band: Literal["High", "Medium", "Low"]
    reasons: list[Reason]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(deal: Deal) -> Prediction:
    row = pd.DataFrame([deal.model_dump()])
    row["decision_maker_engaged"] = row["decision_maker_engaged"].astype(int)
    row = row.astype({"competitors": float, "rep_experience_years": float})
    probability = float(win_probability(row)[0])
    _, effects = get_explainer().explain(row)
    top = effects.iloc[0].sort_values(key=abs, ascending=False).head(5)
    return Prediction(
        win_probability=round(probability, 4),
        band=band(probability),
        reasons=[
            Reason(factor=describe(row.iloc[0], name), effect_points=round(100 * value, 1))
            for name, value in top.items()
        ],
    )
