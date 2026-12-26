# Deal win predictor

[![Tests](https://github.com/anishkumart0711-star/deal-win-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/anishkumart0711-star/deal-win-predictor/actions/workflows/ci.yml)

Sales teams have more open deals than time. This project estimates each deal's chance of being won, ranks the open deals, and shows which factors moved each score.

**[Try the live demo](https://deal-win-predictor.streamlit.app/)** (if it is asleep, click the button to wake it and wait about a minute)

![Scoring a deal and seeing the reasons](docs/score-a-deal.png)

> **All data is synthetic.** I wrote the generator for this project. It contains no real company, customer or deal, and the results say nothing about real-world accuracy.

## Results

Tested on the 2,308 newest closed deals, which were not used for training or model selection.

| Measure | Result | Meaning |
|---|---|---|
| AUC | **0.806** (95% interval 0.789 to 0.823) | How well won deals rank above lost ones; 0.5 is guessing |
| Best possible AUC | 0.816 | Score of the hidden rules that created the data |
| Win rate, top 20% of deals | 82% | Compared with 46% overall |
| Brier score | 0.179 | Error of the probabilities; lower is better |

**The simplest model won.** Five algorithms and a baseline were compared on older deals:

| Model | Log loss | AUC |
|---|---|---|
| **Logistic regression** | **0.546** | **0.798** |
| CatBoost | 0.549 | 0.795 |
| XGBoost | 0.552 | 0.793 |
| Random forest | 0.556 | 0.792 |
| Hist gradient boosting | 0.561 | 0.786 |
| Baseline (always the average) | 0.691 | 0.500 |

The gaps between the top models are small, and the hidden rules are mostly additive, which suits logistic regression. On real CRM data the order could change.

## How it works

```mermaid
flowchart LR
    A[Synthetic CRM data] --> B[Split by date]
    B -->|older deals| C[Compare models with time-ordered folds]
    C --> D[Train the best one]
    B -->|newest deals| E[Test once]
    D --> E
    D --> F[SHAP explanations]
    F --> G[Streamlit app]
    F --> H[FastAPI service]
```

Main decisions:

- **Split by date, not at random.** A sales model predicts future deals, so it is tested on newer ones.
- **Log loss picks the model.** The scores are used as probabilities (chance × deal value), so they have to be accurate as percentages, not only in the right order.
- **No information from after the deal closed.** The outcome and the hidden true probability are kept out of the features, and a test checks this.
- **Explanations in percentage points.** SHAP values are calculated on the probability itself, so "+11.0" means 11 points. They add up exactly to the score.

## Run it

Use Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py          # demo at http://localhost:8501
uvicorn api:app --reload      # API docs at http://localhost:8000/docs
```

Retrain and test:

```bash
pip install -r requirements-dev.txt
python -m deal_win.train
pytest
```

Run the API in Docker:

```bash
docker build -t deal-win-predictor .
docker run -p 8000:8000 deal-win-predictor
```

If retraining selects XGBoost or CatBoost, add that library to `requirements.txt`, because the app and API will need it too.

## Data

`data/deals.csv` has 12,000 invented deals from 2023 to 2025. The newest 510 are still open. The rules that decide the outcome are in [`deal_win/data.py`](deal_win/data.py), and about 8% of competitor counts are removed to imitate gaps in CRM records.

The column `true_win_probability` exists only because the data is synthetic. It is used to calculate the best possible AUC and nothing else.

## Limitations

- **Synthetic data is cleaner than real data.** Real CRM records have late updates, inconsistent entry and changing sales processes.
- **The model misses combinations.** In the hidden rules, a discount helps only when there are competitors, and old deals suffer only without a decision maker. Logistic regression can't learn these unless they are added as features.
- **Explanations are not causes.** They show what the model relied on. They don't prove that booking more meetings would win a deal.
- **No monitoring.** Real use would need drift checks, regular retraining and feedback from sales.

## Project structure

```
app.py                Streamlit demo
api.py                FastAPI service
deal_win/data.py      Synthetic data generator
deal_win/features.py  Feature lists, preprocessing, time split
deal_win/train.py     Model comparison and testing
deal_win/predict.py   Scoring and SHAP explanations
reports/metrics.json  Results shown above
tests/                Automated tests
```

## Author

Anish Kumar · [LinkedIn](https://www.linkedin.com/in/anishkumart0711)

Code and data are available under the [MIT licence](LICENSE).
