# DeepCSAT: Predicting E-Commerce Customer Satisfaction (CSAT) Scores

A Keras/TensorFlow project that predicts a 1 to 5 customer satisfaction score from structured support-ticket fields and the customer's free-text remarks, with a small Flask app for serving.

> **Read this first (scope and honesty note)**
> - The model is **weak**. On the held-out test set it reaches **53.7% accuracy and 0.27 macro F1**. Always predicting "5" scores 69.4% accuracy, so by accuracy alone it does not beat that baseline. CSAT 2, 3 and 4 are barely recognised.
> - Earlier versions of this repo computed agent-level mean CSAT on the full data (including test rows) and fitted scalers, encoders and TF-IDF before the split. That inflated accuracy to 62.5%. This is fixed (see [Issues found and fixed](#issues-found-and-fixed)).
> - `Customer Remarks` and `survey_lag_days` exist only **after** the customer answers the survey. This model is therefore a post-survey analysis tool, **not** an early-warning predictor that runs before the survey.
> - The raw CSV is not in the repo. The pipeline falls back to `data/cleaned_data.csv`.
> - `DeepCSAT_Capstone_Notebook.ipynb` is a legacy exploration notebook with the old leaky code and no saved outputs. Do not quote numbers from it.

## 1. Dataset

`data/cleaned_data.csv`: 85,907 rows, 26 columns, one month of support tickets from an e-commerce platform. The original raw file (`eCommerce_Customer_support_data.csv`) is not included; check its licence before reuse.

| Group | Columns used by the model |
|---|---|
| Categorical (label-encoded) | `channel_name`, `category`, `Sub-category`, `Tenure Bucket`, `Agent Shift` |
| Numeric (standard-scaled) | `response_time_mins`, `survey_lag_days`, `report_hour`, `report_day`, `report_weekday`, `report_month` |
| Agent statistics | mean CSAT of the agent, supervisor and manager (from training rows only), agent ticket count |
| Buckets | `response_time_bucket` (bins 5, 15, 60 min), `price_bucket` (quartiles of `Item_price`, learned on training rows) |
| Text | `Customer Remarks`: 300 TF-IDF features plus 2 TextBlob sentiment scores (302 in total) |

The input vector has **319 features** (17 structured + 302 text).

Target distribution: CSAT 1: 13.1%, 2: 1.5%, 3: 3.0%, 4: 13.1%, **5: 69.4%**.

Data notes: `Item_price` is missing in 80% of rows (68,701 of 85,907). The pipeline fills it with the training median. Missing `Customer Remarks` are replaced by the text "no remarks".

## 2. Pipeline

`python src/train_pipeline.py` runs these steps:

1. Load `data/eCommerce_Customer_support_data.csv` if present, otherwise `data/cleaned_data.csv`.
2. **Split first**: 70% train, 10% validation, 20% test, stratified by CSAT score (seed 42).
3. Fit label encoders, the scaler and agent statistics on the **training rows only**; apply them to validation and test. Agent/supervisor/manager mean CSAT for training rows is computed out-of-fold (5 folds), so a row's own score never enters its own feature. Unseen agents get the global training mean.
4. Fit the TF-IDF vectoriser on training remarks only.
5. Train the ANN (Dense 512, 256, 128, 64 with batch norm, dropout, L2; Adam; class-weighted loss with weights computed from the training split; early stopping and learning-rate reduction).
6. Evaluate on the test set and save the model, encoders, scaler, vectoriser, agent statistics, plots and `results/metrics.json`.

## 3. Measured results

Test set: 17,182 rows (same split in every row of the table), run on Google Colab. Full log: `results/train_run.log`, metrics: `results/metrics.json`, library versions: `results/versions.txt`.

| Version | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| Always predict "5" (baseline) | 0.694 | n/a | n/a |
| Original code (leaky agent means, fit before split) | 0.6251 | 0.6118 | 0.2696 |
| Original code with the three agent-mean features removed | 0.4373 | 0.5058 | 0.2748 |
| **Current code (train-only statistics)** | **0.5373** | **0.5676** | **0.2687** |

The first two rows were measured on Colab during the audit with the original code (commit 99d64ce); their logs were not saved in the repo.

Per-class results of the current model:

| Class | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| CSAT 1 | 0.53 | 0.24 | 0.33 | 2,246 |
| CSAT 2 | 0.04 | 0.05 | 0.05 | 256 |
| CSAT 3 | 0.05 | 0.12 | 0.07 | 512 |
| CSAT 4 | 0.14 | 0.25 | 0.18 | 2,244 |
| CSAT 5 | 0.77 | 0.68 | 0.72 | 11,924 |

How to read this:
- Agent history carries real signal: removing it drops accuracy from 0.54 to 0.44. Only part of the earlier 0.63 was genuine; the rest came from the leak.
- Macro F1 is about 0.27 in all three versions, so the rare classes are not learned. Training stopped after 9 epochs and the best epoch was the first one.
- Class weighting lowers accuracy on purpose (more attention on rare classes), which is why accuracy is below the "always 5" baseline.
- One run on one split with a fixed seed. No cross-validation and no confidence intervals.

## 4. Serving (Flask app)

```bash
python app/app.py        # http://localhost:5000  (development server, debug=True)
```

Endpoints: `/` (form), `/predict` (POST, JSON), `/health`.

```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{
  "channel_name": "Inbound",
  "category": "Order Related",
  "Sub-category": "Installation/demo",
  "Tenure Bucket": "On Job Training",
  "Agent Shift": "Morning",
  "response_time_mins": 15,
  "Customer Remarks": "Very good service, resolved quickly!"
}'
```

Optional fields: `Agent_name`, `Supervisor`, `Manager` (looked up in the saved training statistics; unknown or missing names fall back to the global mean), `Item_price`, and ISO timestamps `Issue_reported at`, `issue_responded`, `Survey_response_Date` (format `YYYY-MM-DD HH:MM`).

Serving checks done during the audit (Colab, 20 Dec 2026):
- 100 training rows were passed through `preprocess_single` and through the training path with the saved artefacts: all 319 features matched (mean absolute difference 0.0). The check script is not included in the repo.
- Sanity checks: a positive remark is predicted as CSAT 5; a very slow response or a low-scoring agent lowers the probability of 5.

## 5. Issues found and fixed

| Problem in the earlier code | Fix |
|---|---|
| Agent/supervisor/manager mean CSAT computed on all rows, including test rows and the row's own score (target leakage) | Training-only statistics; out-of-fold means for training rows |
| Scaler, encoders and TF-IDF fitted before the train/test split | Split first; fit on training rows only |
| Flask app used fixed agent values (4.24 and 100) for every request | Real statistics loaded from `models/agent_stats.pkl` |
| App response-time bucket and price bucket used different rules than training | Same bins and cut points as training |
| App parsed ISO dates day-first (swapping day and month) | ISO parsing |
| App ignored `response_time_mins` from the request | Value from the request is used |
| App text preprocessing differed from training | Same preprocessing function |
| `fillna(..., inplace=True)` on a column had no effect (80% of `Item_price` stayed empty) | Assignment form (raw-data path; the raw file is not in the repo, so this path is untested) |
| README claimed consistent serving, "before-survey" prediction and unmeasured business findings | Rewritten with measured results and limitations |

## 6. Known limitations

- Weak model: see section 3. Not suitable for automatic decisions about customers or agents.
- Text and survey-lag features exist only after the survey, so no pre-survey prediction is possible with this feature set.
- Single split, single seed, no cross-validation; no hyper-parameter search.
- Raw data not in the repo; the raw-data cleaning path (`clean_data`) was not re-run. It computes imputation medians on all rows.
- No ablation of the text features, so their contribution is unmeasured. Statements about response time, sentiment or agent effects are exploratory (`visuals/` EDA plots), not measured effects.
- `models/csat_ann_model.keras` was saved with Keras 3.15.1 / TensorFlow 2.22 / Python 3.13 (`results/versions.txt`). Other Keras versions may fail to load it; retrain with `python src/train_pipeline.py`.
- Flask runs the development server with `debug=True` and `host=0.0.0.0`; do not expose it as is.
- No unit tests, no Docker, no CI.
- Only `confusion_matrix.png` and `training_history.png` in `visuals/` come from the current model; the other plots are EDA from the original analysis.

## 7. Repository layout

```
app/app.py                    Flask app (form, /predict, /health)
src/preprocessing.py          loading and cleaning
src/feature_engineering.py    structured features, agent statistics, encoders, scaler
src/nlp_processing.py         text cleaning, TF-IDF, sentiment
src/model.py                  ANN, training, evaluation
src/train_pipeline.py         end-to-end training (split first)
models/                       trained model, encoders, scaler, TF-IDF vectoriser, agent_stats.pkl
results/                      train_run.log, metrics.json, versions.txt
visuals/                      EDA plots and current-model plots
data/cleaned_data.csv         cleaned dataset (22 MB)
DeepCSAT_Capstone_Notebook.ipynb   legacy exploration notebook (old, leaky modelling cells)
```

## 8. How to run

```bash
pip install -r requirements.txt     # versions used for the reported results
python src/train_pipeline.py        # trains and writes models/, results/, visuals/
python app/app.py                   # serves the model locally
```

The NLP step downloads NLTK data on first use and takes a few minutes on CPU.
