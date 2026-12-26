import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import Deal, app
from deal_win.data import generate_deals
from deal_win.features import FEATURES, split_by_time
from deal_win.predict import band, get_explainer, load_deals, win_probability

client = TestClient(app)
EXAMPLE = Deal.model_config["json_schema_extra"]["example"]


def test_generator_is_reproducible():
    pd.testing.assert_frame_equal(generate_deals(500, seed=1), generate_deals(500, seed=1))


def test_target_and_true_probability_are_not_features():
    assert not {"won", "true_win_probability", "deal_id", "created_date"} & set(FEATURES)


def test_test_deals_are_newer_than_training_deals():
    train, test = split_by_time(generate_deals(2_000))
    assert train["created_date"].max() < test["created_date"].min()
    assert train["won"].notna().all() and test["won"].notna().all()


def test_probabilities_are_valid_with_missing_values():
    deals = load_deals().head(200).copy()
    deals["competitors"] = np.nan
    p = win_probability(deals)
    assert ((p >= 0) & (p <= 1)).all()


def test_explanations_add_up_to_the_prediction():
    deals = load_deals().tail(5)
    base, effects = get_explainer().explain(deals)
    np.testing.assert_allclose(base + effects.sum(axis=1), win_probability(deals), atol=1e-6)


@pytest.mark.parametrize(
    "p, expected", [(0.9, "High"), (0.65, "High"), (0.5, "Medium"), (0.1, "Low")]
)
def test_bands(p, expected):
    assert band(p) == expected


def test_api_prediction():
    body = client.post("/predict", json=EXAMPLE).json()
    assert 0 <= body["win_probability"] <= 1
    assert len(body["reasons"]) == 5


def test_api_accepts_missing_optional_values():
    deal = {k: v for k, v in EXAMPLE.items() if k not in {"competitors", "rep_experience_years"}}
    assert client.post("/predict", json=deal).status_code == 200


@pytest.mark.parametrize("bad", [{"industry": "Space"}, {"deal_value_eur": -5}, {"unknown": 1}])
def test_api_rejects_bad_input(bad):
    assert client.post("/predict", json=EXAMPLE | bad).status_code == 422


def test_streamlit_app_runs_and_filters():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    at.multiselect(key="pipe_region").select("Europe").run()
    assert not at.exception
