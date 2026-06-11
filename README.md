# Hotel Booking Cancellation Risk Scoring

[![CI](https://github.com/andreyloskutov/hotel-booking-cancellation-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/andreyloskutov/hotel-booking-cancellation-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11--3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-38%20passed-brightgreen)
![Ruff](https://img.shields.io/badge/ruff-passing-brightgreen)
![Model](https://img.shields.io/badge/model-XGBoost-FF6600)
![ROC-AUC](https://img.shields.io/badge/test%20ROC--AUC-0.9172-blue)
![PR-AUC](https://img.shields.io/badge/test%20PR--AUC-0.8385-blue)
![Threshold](https://img.shields.io/badge/cost--aware%20threshold-0.31-purple)
![Docker](https://img.shields.io/badge/Docker-local%20build-2496ED?logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1.3-FF6600)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40.0-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

**Author:** Andrey Loskutov  
**Portfolio Project:** Hotel booking cancellation prediction with classification modeling, explainability, and operational decision support  
**Target Roles:** Data Scientist | Machine Learning Engineer | Analytics Engineer  
**Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/hotel-booking-cancellation-risk)

Predict hotel booking cancellations before arrival and translate risk scores into practical deposit, refund, and outreach decisions for revenue managers.

This project is the hospitality revenue-protection project in a 5-project data science portfolio. It is distinct from the other portfolio projects because it focuses on operational risk scoring, cost-aware thresholding, and guest-policy tradeoffs rather than forecasting, churn, RAG, or experimentation.

Quick reviewer path: try the [live app](https://huggingface.co/spaces/andreyloskutov/hotel-booking-cancellation-risk), skim the model card in `reports/model_card.md`, then review the notebook for the full analysis trail.

## Key Results

All metrics below are traceable to `notebooks/01_hotel_cancellation_analysis_refactored.ipynb` and `reports/metrics.json`.

| Result | Value | Source |
|---|---:|---|
| Final model | XGBoost classifier | Notebook Model Comparison / `reports/metrics.json` |
| Clean training dataset | 26,000 bookings | Notebook Cell 9 |
| Cancellation rate after deduplication | 28.6% | Notebook Cell 9 |
| Split | 60 / 20 / 20 stratified | Notebook Cell 23 |
| Validation ROC-AUC | 0.9219 | Notebook Model Comparison / `reports/metrics.json` |
| Validation PR-AUC | 0.8456 | Notebook Model Comparison / `reports/metrics.json` |
| Validation F1 | 0.7508 | Notebook Model Comparison / `reports/metrics.json` |
| Test ROC-AUC | 0.9172 | Notebook Final Test-Set Evaluation / `reports/metrics.json` |
| Test PR-AUC | 0.8385 | Notebook Final Test-Set Evaluation / `reports/metrics.json` |
| Test F1 at cost-aware threshold | 0.6885 | Notebook Final Test-Set Evaluation / `reports/metrics.json` |
| Test precision | 0.5513 | Notebook Final Test-Set Evaluation / `reports/metrics.json` |
| Test recall | 0.9167 | Notebook Final Test-Set Evaluation / `reports/metrics.json` |
| Cost-aware threshold | 0.31 | Notebook Cost-Aware Threshold Optimisation / `reports/metrics.json` |
| Threshold policy | Validation-set proxy cost optimization: 5 * FN + 1 * FP | Notebook Cost-Aware Threshold Optimisation / `reports/metrics.json` |
| Time-based latest-20% ROC-AUC | 0.8826 | Notebook time-based sensitivity check / `reports/metrics.json` |
| Time-based latest-20% PR-AUC | 0.7483 | Notebook time-based sensitivity check / `reports/metrics.json` |
| Top 30% by risk score | Captures 77% of cancellations | Notebook Cell 50 |
| Brier score | 0.1141 | Notebook Cell 42 |

## App And Demo

**Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/hotel-booking-cancellation-risk)

Actual app framework: **Streamlit**.

Primary app entry point:

```bash
streamlit run app/streamlit_app.py
```

Compatibility entry point:

```bash
streamlit run app.py
```

The app loads `models/cancellation_model.joblib` from a repository-relative path, does not train at startup, caches model loading, provides sample bookings, validates inputs before inference, supports CSV batch scoring, and includes a revenue impact simulator for targeted outreach assumptions.

## Live App Walkthrough

The Hugging Face Space exposes the same Streamlit interface committed in this repository: single-booking scoring, CSV batch scoring, and a revenue-impact simulator.

![Single booking risk scoring in the Streamlit app](screenshots/streamlit_single_prediction.png)

**Single-booking scoring:** a revenue manager can enter booking details and get a cancellation probability, risk tier, and policy-oriented recommendation. The displayed example scores an advance online booking at **87% cancellation risk**.

![Batch scoring workflow in the Streamlit app](screenshots/streamlit_batch_prediction.png)

**Batch scoring:** operations teams can upload a booking CSV, score all reservations, download predictions, and immediately see high-risk counts and expected cancellations.

![ROI simulator in the Streamlit app](screenshots/streamlit_ROI_simulator.png)

**ROI simulator:** hiring managers can see the project move past classification metrics into operational tradeoffs: target share, deposit recovery, save rate, outreach cost, revenue at risk, and estimated net value.

## Business Problem

Hotel cancellations create avoidable revenue risk: rooms may be held for guests who cancel, staff and inventory plans can be distorted, and late cancellations can leave little time to resell rooms.

The business objective is to score bookings before arrival so hotel teams can:

- identify high-risk reservations,
- prioritize confirmation outreach,
- apply deposit or non-refundable policies selectively,
- avoid adding friction to low-risk guests,
- understand which booking behaviors drive cancellation risk.

False negatives are missed cancellations and can lead to lost revenue. False positives are bookings incorrectly flagged as risky and can create unnecessary customer friction. The notebook uses a proxy cost function of `5 * FN + 1 * FP` to choose a recall-oriented decision threshold on the validation set.

## Dataset

| Field | Value |
|---|---|
| Dataset | INN Hotels Group booking cancellation records |
| Source | Kaggle: [INN Hotels Group](https://www.kaggle.com/datasets/mariyamalshatta/inn-hotels-group) |
| Raw size | 36,275 rows x 19 columns |
| Clean size | 26,000 rows x 18 columns after dropping `Booking_ID` and exact duplicate rows |
| Duplicate rows removed | 10,275 copies, 28.3% of raw rows |
| Target | `booking_status`: `Canceled` = 1, `Not_Canceled` = 0 |
| Class balance after deduplication | 28.6% canceled, 71.4% not canceled |
| Time period | 2017-2018 |
| Dataset license | CC0: Public Domain, as listed on the Kaggle data card |

Key input fields include `lead_time`, `market_segment_type`, `avg_price_per_room`, `no_of_special_requests`, stay length, room type, meal plan, arrival month, and prior guest history fields.

Deduplication is intentionally performed after dropping `Booking_ID`, because `Booking_ID` is a row identifier and is not used as a model feature. The removed rows are exact matches across all remaining feature and target columns, including lead time, arrival date, room type, price, guest history, and cancellation status. Keeping those copies would overweight repeated system records and distort the target mix: the raw cancellation rate is 32.8%, while the deduplicated modeling table is 28.6% canceled.

The raw CSV is expected at:

```text
data/raw/INNHotelsGroup.csv
```

## Methodology

1. Load `INNHotelsGroup.csv` and validate required columns.
2. Drop `Booking_ID`.
3. Remove exact duplicate rows.
4. Encode `booking_status` as a binary target.
5. Use a stratified 60 / 20 / 20 train, validation, and test split.
6. Fit preprocessing inside sklearn pipelines: one-hot encoding for categorical fields and standard scaling for numeric fields.
7. Compare Logistic Regression, Decision Tree, Random Forest, and XGBoost on the validation set.
8. Select the final model by validation F1.
9. Tune a cost-aware decision threshold on the validation set using `5 * FN + 1 * FP`.
10. Evaluate the selected model once on the held-out test set.
11. Report ROC-AUC and PR-AUC / Average Precision for the imbalanced target.
12. Run a time-based sensitivity check: refit the selected XGBoost configuration on earlier arrival records, tune threshold on the next chronological block, and evaluate on the latest 20%.
13. Generate ROC, precision-recall, calibration, confusion matrix, lift, feature importance, SHAP plots, and segment-level FP/FN error analysis.

Leakage controls:

- `reservation_status` and `reservation_status_date` are not present in the dataset or feature list.
- `Booking_ID` is dropped before modeling.
- Encoding and scaling are fit inside the training pipeline.
- The test set is not used for model selection or threshold tuning.

## Model Comparison

Validation metrics from notebook Cell 34:

| Model | Validation F1 | Validation ROC-AUC | Validation PR-AUC | Precision | Recall | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6810 | 0.8627 | 0.7121 | 0.6259 | 0.7466 | 0.55 |
| Decision Tree (tuned) | 0.7210 | 0.8910 | 0.7780 | 0.7348 | 0.7077 | 0.63 |
| Random Forest | 0.7432 | 0.9071 | 0.8255 | 0.7106 | 0.7789 | 0.46 |
| XGBoost (tuned) | 0.7508 | 0.9219 | 0.8456 | 0.7556 | 0.7460 | 0.59 |

The final model is the tuned XGBoost classifier. Its F1-optimized validation threshold is `0.59`, but the final business threshold used for test-set evaluation is the cost-aware threshold `0.31`.

## Final Evaluation

Held-out test metrics from the notebook final evaluation section and `reports/metrics.json`:

| Metric | Value |
|---|---:|
| Decision threshold | 0.31 |
| Threshold policy | Validation-set proxy cost optimization: 5 * FN + 1 * FP |
| ROC-AUC | 0.9172 |
| PR-AUC / Average Precision | 0.8385 |
| F1 | 0.6885 |
| Precision | 0.5513 |
| Recall | 0.9167 |
| Accuracy | 0.76 |

The selected threshold favors recall. That means the model catches most actual cancellations, but it also flags more bookings that ultimately do not cancel. This is appropriate only if the business accepts additional guest-policy friction in exchange for fewer missed cancellations.

## Model Evidence Pack

The diagnostics below are the reviewer-facing evidence behind the headline metrics and the app behavior.

![Cost-aware threshold optimization](reports/figures/threshold_optimization.png)

**Threshold selection:** the final decision threshold is not the default `0.50`. It is tuned on the validation set to minimize the proxy business cost `5 * FN + 1 * FP`, landing at `0.31`.

![Cumulative gains and lift chart](screenshots/lift_chart.png)

**Actionability:** ranking bookings by risk is useful for operations. The top 30% of bookings by model score capture **77% of cancellations**, which supports targeted outreach instead of blanket policy changes.

![Confusion matrix at the cost-aware threshold](screenshots/confusion_matrix.png)

**Error profile:** at threshold `0.31`, the model catches **1,364** cancellations and misses **124**, intentionally favoring recall while accepting more false positives.

![SHAP feature impact on cancellation risk](screenshots/shap_beeswarm.png)

**Explainability:** SHAP confirms business-plausible drivers: `lead_time`, `no_of_special_requests`, price, and market segment are among the strongest signals.

![Estimated net value vs percentage of bookings targeted](reports/figures/revenue_simulation.png)

**Business translation:** the revenue simulation turns risk scores into a targeting curve, showing how different outreach coverage levels change estimated net value under explicit assumptions.

## Time-Based Sensitivity Check

The primary split is stratified random because the dataset is a compact portfolio dataset and the notebook needs stable train/validation/test class balance. To estimate sensitivity to temporal drift, the notebook also refits the selected XGBoost configuration on earlier arrivals, tunes the threshold on the next chronological block, and evaluates on the latest 20% of arrivals.

| Evaluation setup | Test ROC-AUC | Test PR-AUC | Test F1 | Threshold |
|---|---:|---:|---:|---:|
| Random stratified holdout | 0.9172 | 0.8385 | 0.6885 | 0.31 |
| Time-based latest 20% holdout | 0.8826 | 0.7483 | 0.6716 | 0.18 |

The temporal check is intentionally reported as a sensitivity result, not as a replacement for the primary metrics. It shows the model remains useful on later arrivals, but performance drops, which is the expected warning sign for production monitoring and periodic recalibration.

## Error Analysis, Explainability, and Statistical Interpretation

The notebook includes:

- a confusion matrix at the cost-aware threshold,
- a precision-recall curve for the imbalanced target,
- a calibration curve with Brier score `0.1141`,
- a cumulative lift chart,
- segment-level FP/FN breakdowns by `market_segment_type`, lead-time bucket, risk tier, and predicted-probability band,
- SHAP beeswarm and waterfall plots,
- statsmodels logistic regression diagnostics and odds-ratio interpretation.

Important findings:

- `lead_time` is the strongest cancellation-risk signal in the notebook analysis.
- `no_of_special_requests` is a protective signal.
- Online and offline/corporate booking channels show different cancellation behavior.
- The top 30% of bookings ranked by predicted risk capture 77% of cancellations on the test set.
- The high-risk tier in the notebook contains 1,390 test bookings with a 77.1% cancellation rate.
- Segment error analysis is saved to `reports/segment_error_analysis.json`; the Online segment has the largest absolute FP count, while Offline and Corporate have lower recall.

## Business Recommendations

Use the model as a decision-support tool, not as an automated policy engine.

| Risk tier | Cancellation probability | Suggested action | Rationale |
|---|---:|---|---|
| High | >= 65% | Offer a non-refundable rate or require a larger deposit | Highest cancellation concentration; use where revenue protection is worth guest friction |
| Medium | 35-64% | Send confirmation outreach or request a partial deposit | Balances cancellation risk against customer experience |
| Low | < 35% | Keep standard flexible booking terms | Avoid unnecessary friction for bookings with lower risk |

The notebook includes a revenue simulation with explicit assumptions: ADR `$120`, average stay `2` nights, retention rate `15%`, and contact cost `$5` per booking. These assumptions are illustrative and should be replaced with actual hotel finance assumptions before using the output for pricing or deposit policy.

## Limitations

- The model is trained on 2017-2018 records from one hotel group.
- The primary reported split is stratified random; a separate time-based sensitivity check is included and shows lower latest-period performance.
- Probability calibration should be validated on current live data before operational use.
- Prior guest-history features are useful only if they are available at booking time.
- The app provides risk scoring, CSV batch scoring, and an illustrative revenue impact simulator; simulator assumptions should be replaced with actual hotel finance inputs before operational use.
- Local app and test commands require the dependencies in `requirements.txt`.

## Reproducibility

Pinned dependencies are listed in `requirements.txt`. The project uses centralized relative paths in `src/config.py`, and the saved model is a sklearn pipeline containing preprocessing and the fitted estimator.

Expected environment:

```bash
python -m pip install -r requirements.txt
```

Important files:

| File | Purpose |
|---|---|
| `notebooks/01_hotel_cancellation_analysis_refactored.ipynb` | End-to-end analysis and current metric source |
| `src/preprocessing.py` | Data loading, cleaning, preprocessing pipeline, train/validation/test split |
| `src/train.py` | Model training and validation-set model selection |
| `src/evaluation.py` | Test-set evaluation and plot generation |
| `src/predict.py` | Model loading and inference helpers |
| `app/streamlit_app.py` | Streamlit risk calculator with batch scoring and revenue impact simulator |
| `models/cancellation_model.joblib` | Saved model pipeline |
| `models/model_metadata.json` | Model/app metadata for deployment review |
| `reports/metrics.json` | Current saved model metrics |
| `reports/model_card.md` | Current model card generated from the rerun metrics |
| `reports/segment_error_analysis.json` | Segment-level FP/FN breakdown for reviewer-visible error analysis |

## Repository Structure

```text
hotel-booking-cancellation-prediction/
|-- README.md
|-- requirements.txt
|-- pyproject.toml
|-- Makefile
|-- Dockerfile
|-- .dockerignore
|-- .gitignore
|-- LICENSE
|-- app.py                         # compatibility wrapper for app/streamlit_app.py
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- README.md
|   |-- raw/
|   |   `-- .gitkeep              # place INNHotelsGroup.csv here locally
|   `-- processed/
|-- models/
|   |-- cancellation_model.joblib
|   `-- model_metadata.json
|-- notebooks/
|   `-- 01_hotel_cancellation_analysis_refactored.ipynb
|-- reports/
|   |-- metrics.json
|   |-- model_card.md
|   |-- segment_error_analysis.json
|   `-- figures/
|       |-- revenue_simulation.png
|       `-- threshold_optimization.png
|-- screenshots/
|   |-- confusion_matrix.png
|   |-- lift_chart.png
|   |-- roc_curve.png
|   |-- shap_beeswarm.png
|   |-- streamlit_batch_prediction.png
|   |-- streamlit_ROI_simulator.png
|   `-- streamlit_single_prediction.png
|-- src/
|   |-- config.py
|   |-- preprocessing.py
|   |-- train.py
|   |-- evaluation.py
|   `-- predict.py
|-- tests/
|   |-- conftest.py
|   `-- test_*.py
`-- .github/
    `-- workflows/
        `-- ci.yml
```

## How to Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset:

```text
data/raw/INNHotelsGroup.csv
```

Train the model:

```bash
make train
```

Evaluate the model and regenerate plots:

```bash
make evaluate
```

Run tests:

```bash
make test
```

Run the Streamlit app:

```bash
make app
```

## Deployment Notes

Primary deployment target: **Docker**.

The repository includes a Dockerfile for the Streamlit app:

```bash
docker build -t hotel-cancellation .
docker run --rm -p 8501:8501 hotel-cancellation
```

Local launch command:

```bash
streamlit run app/streamlit_app.py
```

## License and Attribution

Code license: MIT, see `LICENSE`.

Dataset attribution: [INN Hotels Group](https://www.kaggle.com/datasets/mariyamalshatta/inn-hotels-group) on Kaggle. The Kaggle data card lists the dataset license as **CC0: Public Domain**.

## Author and Links

Created by **Andrey Loskutov** as part of a professional Data Science / ML / AI / Analytics portfolio.

- GitHub: [andreyloskutov](https://github.com/andreyloskutov)
- LinkedIn: [Andrey Loskutov](https://www.linkedin.com/in/andreyloskutov/) 
- Website: [Website](https://www.andreyloskutov.com)
- Live Demo: [Hotel Booking Cancellation Risk](https://huggingface.co/spaces/andreyloskutov/hotel-booking-cancellation-risk)
- Repository: [Hotel Booking Cancellation Risk](https://github.com/andreyloskutov/hotel-booking-cancellation-prediction)
