# Model Card: Hotel Booking Cancellation Classifier

> Version 1.3 - Last updated: 2026-06-10

## Model Details

| Field | Value |
|---|---|
| Type | Binary classifier |
| Final estimator | XGBoost classifier wrapped in an sklearn Pipeline |
| Serialized artifact | `models/cancellation_model.joblib` |
| Metrics artifact | `reports/metrics.json` |
| Metadata artifact | `models/model_metadata.json` |
| Training command | `python -m src.train` |
| Evaluation command | `python -m src.evaluation` |
| App entry point | `streamlit run app/streamlit_app.py` |

## Intended Use

The model scores hotel bookings before arrival so revenue and operations teams can prioritize confirmation outreach, deposit policy review, and non-refundable rate offers for higher-risk reservations.

Intended users:

- hotel revenue managers,
- operations analysts,
- portfolio reviewers evaluating applied ML work.

Out-of-scope uses:

- fraud detection,
- creditworthiness decisions,
- automated guest restrictions without human review,
- deployment outside hotel revenue management without recalibration.

## Data

| Field | Value |
|---|---|
| Dataset | INN Hotels Group booking cancellation records |
| Source | Kaggle: [INN Hotels Group](https://www.kaggle.com/datasets/mariyamalshatta/inn-hotels-group) |
| Raw shape | 36,275 rows x 19 columns |
| Clean shape | 26,000 rows x 18 columns |
| Duplicate rows removed | 10,275 copies, 28.3% of raw rows |
| Target | `booking_status` |
| Positive class | `Canceled` |
| Negative class | `Not_Canceled` |
| Class balance after deduplication | 28.6% canceled, 71.4% not canceled |
| Time period | 2017-2018 |
| Dataset license | CC0: Public Domain, as listed on the Kaggle data card |

Deduplication is performed after dropping `Booking_ID`, which is a row identifier rather than a model input. The removed rows are exact matches across all remaining feature and target columns, including lead time, arrival date, room type, price, guest-history fields, and cancellation status. Removing these copies prevents repeated system records from overweighting the model fit and documents the base-rate change from 32.8% canceled in the raw file to 28.6% canceled in the cleaned modeling table.

## Training And Selection

The notebook and `src.train` use the same modeling design:

- drop `Booking_ID`,
- remove exact duplicate rows,
- encode `booking_status` as a binary target,
- split data into stratified 60/20/20 train, validation, and test sets,
- fit preprocessing inside sklearn Pipelines,
- compare Logistic Regression, tuned Decision Tree, Random Forest, and tuned XGBoost on validation data,
- select the final model by validation F1,
- tune the final business threshold on validation data with the proxy cost function `5 * FN + 1 * FP`,
- evaluate once on the held-out test set,
- report PR-AUC / Average Precision for the imbalanced target,
- run a time-based sensitivity check using earlier arrival records for training and later arrivals for testing.

## Validation Metrics

| Model | Validation F1 | Validation ROC-AUC | Validation PR-AUC | Precision | Recall | F1 threshold |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6810 | 0.8627 | 0.7121 | 0.6259 | 0.7466 | 0.55 |
| Decision Tree | 0.7210 | 0.8910 | 0.7780 | 0.7348 | 0.7077 | 0.63 |
| Random Forest | 0.7432 | 0.9071 | 0.8255 | 0.7106 | 0.7789 | 0.46 |
| XGBoost | 0.7508 | 0.9219 | 0.8456 | 0.7556 | 0.7460 | 0.59 |

Selected model: XGBoost.

## Final Test Metrics

Held-out test metrics use the cost-aware decision threshold from validation data.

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
| Brier score | 0.1141 |

The threshold is recall-oriented. It catches most cancellations but also flags more bookings that ultimately do not cancel. This is appropriate only when the business accepts additional guest-policy friction to reduce missed cancellations.

## Time-Based Sensitivity

The notebook and `src.train` include a chronological sensitivity check. The selected XGBoost configuration is refit on the earliest 60% of arrivals, its threshold is tuned on the next 20%, and it is evaluated on the latest 20%.

| Evaluation setup | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Random stratified holdout | 0.9172 | 0.8385 | 0.6885 | 0.5513 | 0.9167 | 0.31 |
| Time-based latest 20% holdout | 0.8826 | 0.7483 | 0.6716 | 0.6163 | 0.7377 | 0.18 |

The time-based result remains directionally useful but weaker than the random holdout. This is a practical drift warning: production use should monitor recent-period calibration and recall, not only aggregate historical metrics.

## Segment Error Analysis

Segment-level FP/FN analysis is saved in `reports/segment_error_analysis.json`.

| Segment view | Reviewer takeaway |
|---|---|
| `market_segment_type` | Online has the largest absolute FP count; Offline and Corporate have lower recall |
| Lead-time bucket | Very short lead times have lower recall, while 181-365 day lead times are high-risk and high-recall |
| Risk tier | High-risk bookings have 77.1% cancellation rate on the test set |
| Probability band | 20-40% probabilities contain both avoidable friction and missed cancellations near the decision boundary |

## Lift And Policy Tiers

| Segment | Test-set result |
|---|---:|
| Top 10% by risk score | Captures 33% of cancellations |
| Top 20% by risk score | Captures 59% of cancellations |
| Top 30% by risk score | Captures 77% of cancellations |
| Top 40% by risk score | Captures 87% of cancellations |

| Risk tier | Probability range | Recommended action |
|---|---:|---|
| High | >= 65% | Offer a non-refundable rate or require a larger deposit where policy allows |
| Medium | 35-64% | Send confirmation outreach or request a partial deposit |
| Low | < 35% | Keep standard flexible booking terms |

## Explainability

The project includes global and local SHAP outputs:

- `reports/figures/shap_beeswarm.png`
- `reports/figures/shap_waterfall_high_risk.png`
- `reports/figures/shap_waterfall_low_risk.png`

The notebook identifies `lead_time` as the strongest cancellation-risk signal and `no_of_special_requests` as a protective signal.

## App And Deployment

The Streamlit app:

- loads `models/cancellation_model.joblib`,
- does not train at startup,
- supports single-booking scoring,
- supports CSV batch scoring with downloadable predictions,
- includes an illustrative revenue impact simulator,
- uses business-language risk tier recommendations.

Hosted demo: [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/hotel-booking-cancellation-risk).

Docker deployment copies `reports/metrics.json` into the image so the Streamlit app uses the saved cost-aware decision threshold of `0.31` instead of falling back to the default `0.50`.

## Limitations

- The dataset represents 2017-2018 records from one hotel group.
- The primary split is stratified random; a separate time-based sensitivity check is included and shows lower latest-period performance.
- The cost function is a proxy, not verified hotel finance data.
- Revenue simulator outputs are illustrative and should be replaced with actual ADR, stay length, retention, deposit, and outreach assumptions.
- The dataset is publicly available on Kaggle under CC0: Public Domain, but users should still confirm the current Kaggle data card before external reuse.
- Probability calibration should be monitored on current live data before operational use.

## Monitoring Recommendations

| Signal | Suggested action |
|---|---|
| Cancellation base rate shifts materially | Recheck calibration and segment performance |
| ROC-AUC or recall drops on recent labeled bookings | Retrain and compare with current model |
| Channel mix changes | Revalidate risk tiers by market segment |
| Deposit or refund policy changes | Re-estimate cost assumptions and threshold |
