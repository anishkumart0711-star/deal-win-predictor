"""Streamlit demo. Run with: streamlit run app.py"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from deal_win.data import DEAL_TYPES, INDUSTRIES, LEAD_SOURCES, REGIONS
from deal_win.predict import (
    ROOT,
    band,
    describe,
    get_explainer,
    load_deals,
    win_probability,
)

BLUE, RED, GREY = "#257de0", "#dc3c3d", "#8a8a8a"
HELPS, HURTS = "Raises the chance", "Lowers the chance"

st.set_page_config(page_title="Deal win predictor", page_icon=":material/handshake:", layout="wide")


@st.cache_resource(show_spinner="Preparing the explanations…")
def explainer():
    return get_explainer()


@st.cache_data
def open_deals() -> pd.DataFrame:
    deals = load_deals()
    deals = deals[deals["won"].isna()].drop(columns=["won", "true_win_probability"])
    deals["win_probability"] = win_probability(deals)
    deals["chance_pct"] = 100 * deals["win_probability"]
    deals["band"] = deals["win_probability"].map(band)
    deals["expected_value_eur"] = deals["win_probability"] * deals["deal_value_eur"]
    return deals


def show_result(deal: pd.DataFrame) -> None:
    probability = float(win_probability(deal)[0])
    base, effects = explainer().explain(deal)
    left, right = st.columns([1, 3], gap="large")
    left.metric("Chance of winning", f"{probability:.0%}")
    left.markdown(f"**{band(probability)}** priority band")
    left.caption(f"The average past deal scores {base:.0%}.")

    row = deal.iloc[0]
    chart = pd.DataFrame(
        {
            "factor": [describe(row, name) for name in effects.columns],
            "points": 100 * effects.iloc[0].to_numpy(),
        }
    )
    chart = chart.reindex(chart["points"].abs().sort_values(ascending=False).index).head(8)
    chart["effect"] = chart["points"].map(lambda v: HELPS if v >= 0 else HURTS)
    chart["label"] = chart["points"].map("{:+.1f}".format)
    limit = max(10.0, float(chart["points"].abs().max()) * 1.25)
    base_chart = alt.Chart(chart).encode(
        y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, ticks=False)),
        x=alt.X(
            "points:Q",
            title="Effect on win chance (percentage points)",
            scale=alt.Scale(domain=[-limit, limit]),
        ),
        tooltip=[
            alt.Tooltip("factor:N", title="Factor"),
            alt.Tooltip("label:N", title="Points"),
        ],
    )
    bars = base_chart.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "effect:N",
            title=None,
            scale=alt.Scale(domain=[HELPS, HURTS], range=[BLUE, RED]),
            legend=alt.Legend(orient="top"),
        )
    )
    text = [
        base_chart.transform_filter(rule)
        .mark_text(align=align, dx=dx, color=GREY)
        .encode(text="label:N")
        for rule, align, dx in [
            ("datum.points >= 0", "left", 5),
            ("datum.points < 0", "right", -5),
        ]
    ]
    right.markdown("**Why this score?** The eight strongest factors")
    right.altair_chart(alt.layer(bars, *text).properties(height=310), width="stretch")
    st.caption(
        "These effects describe patterns the model learned. They don't prove that changing "
        "a factor would change the result."
    )


st.title("Deal win predictor")
st.write("Estimates how likely a sales deal is to be won, and shows why.")
st.info(
    "All deals here are synthetic. This is a portfolio demo, not a tool for real sales decisions.",
    icon=":material/info:",
)

score_tab, pipeline_tab, quality_tab = st.tabs(["Score a deal", "Rank open deals", "Model quality"])

with score_tab:
    a, b, c = st.columns(3, gap="large")
    with a:
        deal_type = st.selectbox("Deal type", DEAL_TYPES)
        industry = st.selectbox("Industry", INDUSTRIES)
        region = st.selectbox("Region", REGIONS)
        lead_source = st.selectbox("Lead source", LEAD_SOURCES)
    with b:
        value = st.number_input("Deal value (EUR)", 3_000, 2_000_000, 60_000, step=5_000)
        discount = st.slider("Discount (%)", 0, 45, 10)
        competitors = st.slider("Competitors", 0, 6, 2)
        relationship = st.slider(
            "Customer relationship (years)",
            0,
            20,
            3,
            disabled=deal_type == "New customer",
            help="Not used for new customers.",
        )
    with c:
        sponsor = st.toggle("Decision maker engaged", value=True)
        meetings = st.slider("Meetings in last 30 days", 0, 12, 3)
        silent = st.slider("Days since last contact", 0, 90, 5)
        age = st.slider("Deal age (days)", 3, 320, 45)
        rep = st.slider("Sales rep experience (years)", 0, 25, 4)
    st.divider()
    show_result(
        pd.DataFrame(
            [
                {
                    "industry": industry,
                    "region": region,
                    "deal_type": deal_type,
                    "lead_source": lead_source,
                    "deal_value_eur": float(value),
                    "relationship_years": 0.0
                    if deal_type == "New customer"
                    else float(relationship),
                    "competitors": float(competitors),
                    "discount_pct": float(discount),
                    "decision_maker_engaged": int(sponsor),
                    "meetings_last_30d": meetings,
                    "days_since_contact": float(silent),
                    "deal_age_days": float(age),
                    "rep_experience_years": float(rep),
                }
            ]
        )
    )

with pipeline_tab:
    deals = open_deals()
    f1, f2, f3 = st.columns(3)
    regions = f1.multiselect("Region", REGIONS, placeholder="All regions", key="pipe_region")
    types = f2.multiselect("Deal type", DEAL_TYPES, placeholder="All deal types", key="pipe_type")
    order = f3.selectbox("Rank by", ["Win probability", "Expected value"])
    view = (
        deals[
            (deals["region"].isin(regions) if regions else True)
            & (deals["deal_type"].isin(types) if types else True)
        ]
        if regions or types
        else deals
    )
    view = view.sort_values(
        "win_probability" if order == "Win probability" else "expected_value_eur", ascending=False
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Open deals", f"{len(view):,}")
    m2.metric("Total value", f"€{view['deal_value_eur'].sum() / 1e6:,.1f}M")
    m3.metric("Expected value", f"€{view['expected_value_eur'].sum() / 1e6:,.1f}M")
    if view.empty:
        st.write("No open deals match these filters.")
    else:
        st.dataframe(
            view[
                [
                    "deal_id",
                    "chance_pct",
                    "band",
                    "deal_value_eur",
                    "expected_value_eur",
                    "deal_type",
                    "industry",
                    "region",
                ]
            ],
            hide_index=True,
            width="stretch",
            height=330,
            column_config={
                "deal_id": "Deal",
                "chance_pct": st.column_config.ProgressColumn(
                    "Chance of winning", format="%.0f%%", min_value=0, max_value=100
                ),
                "band": "Band",
                "deal_value_eur": st.column_config.NumberColumn("Value (EUR)", format="localized"),
                "expected_value_eur": st.column_config.NumberColumn(
                    "Expected value (EUR)",
                    format="%,.0f",
                    help="Deal value multiplied by the chance of winning",
                ),
                "deal_type": "Deal type",
                "industry": "Industry",
                "region": "Region",
            },
        )
        chosen = st.selectbox("Explain a deal", view["deal_id"])
        show_result(view[view["deal_id"] == chosen])

with quality_tab:
    report = json.loads((ROOT / "reports" / "metrics.json").read_text())
    test = report["test"]
    st.markdown(
        f"Tested once on the **{test['deals']:,} newest closed deals**, which the model never saw "
        f"in training. Selected model: **{report['selected_model']}**."
    )
    q1, q2, q3 = st.columns(3)
    q1.metric(
        "AUC",
        f"{test['auc']:.3f}",
        help="How well the model ranks won deals above lost ones. 0.5 is guessing, 1.0 is perfect.",
    )
    q2.metric(
        "Best possible AUC",
        f"{test['best_possible_auc']:.3f}",
        help="The score of the hidden rules behind the data. Only synthetic data has this.",
    )
    q3.metric(
        "Win rate in the top 20%",
        f"{test['top_20pct_win_rate']:.0%}",
        help=f"The overall win rate in the test set is {test['win_rate']:.0%}.",
    )

    left, right = st.columns(2, gap="large")
    left.markdown("**Can you trust the percentages?** Dots on the line mean yes")
    points = pd.DataFrame(test["calibration"])
    axis = alt.Axis(format="%")
    dots = (
        alt.Chart(points)
        .mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=BLUE))
        .encode(
            x=alt.X(
                "predicted:Q", title="Predicted chance", axis=axis, scale=alt.Scale(domain=[0, 1])
            ),
            y=alt.Y(
                "observed:Q", title="Actual win rate", axis=axis, scale=alt.Scale(domain=[0, 1])
            ),
            tooltip=[
                alt.Tooltip("predicted:Q", title="Predicted", format=".0%"),
                alt.Tooltip("observed:Q", title="Actual", format=".0%"),
            ],
        )
    )
    line = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(color=GREY, strokeWidth=1, strokeDash=[4, 4])
        .encode(x="x:Q", y="y:Q")
    )
    left.altair_chart((line + dots).properties(height=320), width="stretch")

    right.markdown("**Model comparison** Cross-validated on older deals, lower log loss is better")
    right.dataframe(
        pd.DataFrame(report["comparison"])[["model", "cv_log_loss", "cv_auc", "cv_brier"]],
        hide_index=True,
        width="stretch",
        column_config={
            "model": "Model",
            "cv_log_loss": st.column_config.NumberColumn("Log loss", format="%.3f"),
            "cv_auc": st.column_config.NumberColumn("AUC", format="%.3f"),
            "cv_brier": st.column_config.NumberColumn("Brier score", format="%.3f"),
        },
    )
