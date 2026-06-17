# DeepCSAT: E-Commerce Customer Satisfaction Score Prediction

> **AlmaBetter Capstone Project 4 — Deep Learning**
> Predicting Customer Satisfaction (CSAT) scores using an Artificial Neural Network (ANN), built on structured interaction data and NLP-derived features from customer feedback text.

---

## Project Details

| Field | Details |
|-------|---------|
| **Capstone Project** | Capstone Project 4 — Deep Learning |
| **Project Title** | DeepCSAT: Customer Satisfaction Prediction |
| **Project Folder Name** | `deepcsat_ecommerce_prediction` |
| **Conda Environment Name** | `deepcsat_dl` |
| **Python Version** | Python 3.10 |
| **Environment Manager** | Anaconda (Conda) |
| **IDE** | Visual Studio Code (launched via Anaconda) |

### Environment Setup

```bash
# Create the Conda environment
conda create -n deepcsat_dl python=3.10

# Activate the environment
conda activate deepcsat_dl

# Install dependencies
pip install -r requirements.txt
```

> **Note:** This project uses Anaconda as the environment manager. Visual Studio Code should be launched after activating the `deepcsat_dl` Conda environment in the terminal, or from within Anaconda Navigator, to ensure the correct Python interpreter (`python=3.10`) is used.

---

## Table of Contents

1. [Project Description](#project-description)
2. [Project Background](#project-background)
3. [Dataset Overview](#dataset-overview)
4. [Project Architecture](#project-architecture)
5. [Methodology](#methodology)
6. [Model Architecture](#model-architecture)
7. [Results and Evaluation](#results-and-evaluation)
8. [How to Run](#how-to-run)
9. [Local Deployment](#local-deployment)
10. [Business Insights and Recommendations](#business-insights-and-recommendations)
11. [Real-World Challenges](#real-world-challenges)
12. [Future Improvements](#future-improvements)
13. [Requirements](#requirements)

---

## Project Description

### Overview

This project focuses on predicting Customer Satisfaction (CSAT) scores using Deep Learning Artificial Neural Networks (ANN). In the context of e-commerce, understanding customer satisfaction through their interactions and feedback is crucial for enhancing service quality, customer retention, and overall business growth. By leveraging advanced neural network models, this project accurately forecasts CSAT scores based on a wide range of interaction-related features, providing actionable insights for service improvement.

### Project Background

Customer satisfaction in the e-commerce sector is a pivotal metric that influences loyalty, repeat business, and word-of-mouth marketing. Traditionally, companies have relied on direct surveys to gauge customer satisfaction, which can be time-consuming and may not always capture the full spectrum of customer experiences. With the advent of deep learning, it is now possible to predict customer satisfaction scores in near real-time, offering a granular view of service performance and identifying areas for immediate improvement.

---

## Dataset Overview

The dataset captures customer satisfaction scores over a one-month period on an e-commerce platform named "Shopzilla." It consists of the following features:

| Column | Type | Description |
|--------|------|--------------|
| Unique id | integer | Unique identifier for each record |
| Channel name | string | Name of the customer service channel |
| Category | string | Category of the interaction |
| Sub-category | string | Sub-category of the interaction |
| Customer Remarks | string | Feedback provided by the customer |
| Order id | integer | Identifier for the order associated with the interaction |
| Order date time | datetime | Date and time of the order |
| Issue reported at | datetime | Timestamp when the issue was reported |
| Issue responded | datetime | Timestamp when the issue was responded to |
| Survey response date | datetime | Date of the customer survey response |
| Customer city | string | City of the customer |
| Product category | string | Category of the product |
| Item price | float | Price of the item |
| Connected handling time | float | Time taken to handle the interaction |
| Agent name | string | Name of the customer service agent |
| Supervisor | string | Name of the supervisor |
| Manager | string | Name of the manager |
| Tenure Bucket | string | Bucket categorizing agent tenure |
| Agent Shift | string | Shift timing of the agent |
| CSAT Score | integer | Customer Satisfaction (CSAT) score, target variable (1-5) |

The cleaned and feature-engineered dataset (`data/cleaned_data.csv`) contains 85,907 records across 26 columns after preprocessing.

---

## Project Goal

The primary goal of this project is to develop a deep learning model that can accurately predict CSAT scores based on customer interactions and feedback, giving e-commerce businesses a tool to monitor and enhance customer satisfaction in real time.

### Specific Objectives

- **Data Preparation:** Clean and preprocess the dataset to ensure it is suitable for training a deep learning model.
- **Feature Engineering:** Identify and engineer features from the dataset that are most predictive of CSAT scores.
- **Model Development:** Design and train a deep learning ANN model to predict CSAT scores.
- **Evaluation:** Assess the model's performance using appropriate metrics and validate its predictive accuracy.
- **Insight Generation:** Analyze the model's predictions to identify trends, patterns, and areas for service improvement.
- **Local Deployment:** Deploy the model on a local system to provide ongoing predictions and insights into customer satisfaction.

---

## Project Architecture

```
deepcsat_ecommerce_prediction/
│
├── data/
│   └── cleaned_data.csv              # Cleaned and feature-engineered dataset
│
├── src/
│   ├── preprocessing.py              # Data loading, cleaning, datetime parsing
│   ├── feature_engineering.py        # Encoding, scaling, agent aggregation features
│   ├── nlp_processing.py             # Text cleaning, TF-IDF, sentiment scoring
│   ├── model.py                      # ANN architecture, training, evaluation
│   └── train_pipeline.py             # End-to-end orchestration script
│
├── app/
│   └── app.py                        # Flask app for local deployment
│
├── models/
│   ├── csat_ann_model.keras          # Trained ANN model
│   ├── encoders.pkl                  # Fitted LabelEncoders
│   ├── scaler.pkl                    # Fitted StandardScaler
│   ├── tfidf_vectorizer.pkl          # Fitted TF-IDF vectorizer
│   └── meta.pkl                      # Feature dimension metadata
│
├── visuals/
│   ├── csat_distribution.png
│   ├── channel_category_analysis.png
│   ├── response_time_vs_csat.png
│   ├── agent_performance.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   └── training_history.png
│
├── DeepCSAT_Capstone_Notebook.ipynb   # Full EDA, reasoning, and modeling notebook
├── requirements.txt
└── README.md
```

---

## Methodology

### 1. Data Preprocessing (`src/preprocessing.py`)

- Removal of exact duplicate rows.
- Parsing of all datetime columns (`Issue_reported at`, `issue_responded`, `Survey_response_Date`) with error coercion.
- Derivation of temporal features from the issue-reported timestamp: hour, day, weekday, and month.
- Computation of `response_time_mins` (time elapsed between issue reported and issue responded), clipped to a realistic 0-1440 minute range.
- Computation of `survey_lag_days` (days between issue report and survey response), clipped to 0-60 days.
- Text normalization of `Customer Remarks` (lower-casing, whitespace stripping, missing-value fill).
- Median imputation for numeric fields (`Item_price`, `connected_handling_time`, `response_time_mins`, `survey_lag_days`).
- Categorical imputation with an explicit "Unknown" label for `Customer_City` and `Product_category`.

### 2. Feature Engineering (`src/feature_engineering.py`)

- **Agent performance features:** historical mean CSAT score per agent, supervisor, and manager, plus agent ticket volume as a proxy for experience.
- **Response-time bucketing:** an ordinal feature (Fast / Normal / Slow / Very Slow) derived from response time in minutes.
- **Price bucketing:** quartile-based binning of item price.
- **Categorical encoding:** label encoding applied to channel name, category, sub-category, tenure bucket, and agent shift.
- **Numeric scaling:** standardization (zero mean, unit variance) applied to all numeric features prior to model input.

### 3. NLP Processing (`src/nlp_processing.py`)

- **Text cleaning:** lower-casing, URL removal, punctuation and digit stripping, whitespace collapsing.
- **Tokenization and lemmatization:** stopword removal using a built-in stopword list, with rule-based suffix-stripping lemmatization (NLTK's WordNetLemmatizer is used automatically when available).
- **Sentiment scoring:** polarity and subjectivity scores computed via TextBlob.
- **TF-IDF vectorization:** up to 300 unigram and bigram features extracted from customer remarks (`min_df=2`, sublinear term frequency scaling).

### 4. Feature Combination

The final model input combines 17 structured features (numeric, encoded categorical, and agent-aggregation features) with 302 NLP-derived features (300 TF-IDF terms plus 2 sentiment scores), producing a 319-dimensional feature vector per record.

---

## Model Architecture

The CSAT prediction task is framed as a 5-class classification problem (CSAT scores 1 through 5). The model is a fully connected ANN built in Keras/TensorFlow:

```
Input (319 features)
   → BatchNormalization
   → Dense(512) → BatchNorm → ReLU → Dropout(0.40)
   → Dense(256) → BatchNorm → ReLU → Dropout(0.30)
   → Dense(128) → BatchNorm → ReLU → Dropout(0.20)
   → Dense(64)  → ReLU
   → Dense(5, activation="softmax")
```

**Design choices:**

- **L2 regularization** (1e-4) on the first three dense blocks to reduce overfitting.
- **Batch normalization** after each dense layer for training stability and faster convergence.
- **Progressive dropout** (0.40 → 0.30 → 0.20) to regularize earlier, wider layers more aggressively.
- **Class weighting** (`compute_class_weight="balanced"`) to address the class imbalance typical of CSAT distributions, where high scores (4-5) dominate.
- **Callbacks:** early stopping on validation loss (patience = 8, restoring best weights), model checkpointing on best validation accuracy, and learning-rate reduction on plateau (factor = 0.5, patience = 4).
- **Optimizer:** Adam with an initial learning rate of 1e-3.
- **Data split:** 70% train / 10% validation / 20% test, stratified by class to preserve the score distribution across splits.

---

## Results and Evaluation

The trained model is evaluated on a held-out test set using:

- **Accuracy**
- **Weighted F1-score** (accounts for class imbalance)
- **Macro F1-score** (treats all classes equally)
- **Confusion matrix** (`visuals/confusion_matrix.png`)
- **Training/validation loss and accuracy curves** (`visuals/training_history.png`)

Supporting exploratory visuals are provided in the `visuals/` directory, covering the CSAT score distribution, channel and category breakdowns, the relationship between response time and CSAT, and agent-level performance patterns.

For a complete walkthrough including exploratory data analysis, feature-by-feature reasoning, and detailed evaluation output, refer to `DeepCSAT_Capstone_Notebook.ipynb`.

---

## How to Run

### Prerequisites

**Step 1: Set up the Conda environment**

```bash
conda create -n deepcsat_dl python=3.10
conda activate deepcsat_dl
```

**Step 2: Install dependencies**

```bash
pip install -r requirements.txt
```

> **IDE Setup:** Open Visual Studio Code after activating the `deepcsat_dl` environment. Select the Conda interpreter via **Ctrl+Shift+P → Python: Select Interpreter**.

### Running the Training Pipeline

The full pipeline — preprocessing, feature engineering, NLP processing, model training, and evaluation — runs end-to-end from the project root:

```bash
python src/train_pipeline.py
```

This script will:

1. Load and clean the raw dataset.
2. Engineer structured and NLP features.
3. Train the ANN with early stopping and learning-rate scheduling.
4. Evaluate the model on the held-out test set.
5. Save the trained model, encoders, scaler, vectorizer, and evaluation plots.

### Running Individual Modules

Each module in `src/` can also be run independently for testing:

```bash
python src/preprocessing.py
python src/feature_engineering.py
python src/nlp_processing.py
python src/model.py
```

---

## Local Deployment

A Flask web application is included for serving real-time predictions from the trained model.

### Starting the App

```bash
python app/app.py
```

The app starts on `http://localhost:5000` and exposes:

- **`/`** — a web form for entering interaction details (channel, category, sub-category, tenure bucket, agent shift, response time, and customer remarks) and viewing the predicted CSAT score with class probabilities.
- **`/predict`** (POST) — a JSON API endpoint that accepts the same fields and returns the predicted CSAT score, confidence, and per-class probabilities.
- **`/health`** (GET) — a health-check endpoint returning model status and input dimensionality.

### Example API Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "channel_name": "Inbound",
        "category": "Order Related",
        "Sub-category": "Installation/demo",
        "Tenure Bucket": "On Job Training",
        "Agent Shift": "Morning",
        "response_time_mins": 15,
        "Customer Remarks": "Very good service, resolved quickly!"
      }'
```

At inference time, a single request is passed through the identical preprocessing, feature engineering, and NLP pipeline used during training, ensuring consistency between training-time and serving-time feature representations.

---

## Business Insights and Recommendations

### Service Quality

- Response time is a strong driver of satisfaction; interactions resolved quickly are associated with materially higher CSAT scores. Prioritizing faster first-response times, particularly for high-risk categories, is likely to yield measurable CSAT improvement.
- Sentiment extracted from customer remarks adds meaningful predictive signal beyond structured fields alone, suggesting that monitoring remark sentiment in near real time could serve as an early warning indicator for dissatisfaction.

### Agent and Team Management

- Historical agent-level mean CSAT is one of the most informative features, indicating consistent performance differences across agents. This supports targeted coaching for agents with below-average historical CSAT rather than blanket training programs.
- Tenure bucket and shift timing both influence outcomes, suggesting that staffing and scheduling decisions can be informed by predicted satisfaction risk during specific shifts.

### Operational Monitoring

- The trained model can be used to flag predicted low-CSAT interactions before the customer survey is even completed, enabling proactive service recovery (for example, a follow-up call) on high-risk tickets.
- Category and sub-category patterns in the confusion matrix can highlight specific interaction types that are systematically harder to satisfy, guiding process-level fixes rather than purely agent-level ones.

---

## Real-World Challenges

| Challenge | Impact | Mitigation Applied / Suggested |
|-----------|--------|---------------------------------|
| Class imbalance | CSAT scores skew toward 4 and 5 | Balanced class weighting during training |
| Sparse/missing fields | Item price, handling time, city often missing | Median/categorical imputation |
| Free-text variability | Customer remarks vary widely in length and quality | TF-IDF with bigram support, sentiment scoring, lemmatization |
| Data leakage risk | Agent-level aggregates computed from the same data used for prediction | Acceptable for this dataset version, but in production should be computed only from prior, non-overlapping periods |
| Generalization to new agents/categories | New agents or sub-categories not seen during training | Encoders fall back to a known default class for unseen categories at inference time |

---

## Future Improvements

- Replace TF-IDF with contextual text embeddings (for example, sentence transformers) to better capture semantic meaning in customer remarks.
- Recompute agent, supervisor, and manager aggregate features using only historical data prior to each interaction, to eliminate potential leakage in a production setting.
- Add SHAP-based explainability to support agent-level and category-level interpretation of individual predictions.
- Containerize the Flask application with Docker for more portable local or cloud deployment.
- Build a lightweight monitoring dashboard to track predicted CSAT trends over time by channel, category, and agent.

---

## Requirements

```
tensorflow>=2.15.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
flask>=3.0.0
textblob>=0.17.0
nltk>=3.8.0
wordcloud>=1.9.0
imbalanced-learn>=0.11.0
```

---

## Submission Checklist (AlmaBetter Capstone Project 4)

- [x] Source code: preprocessing, feature engineering, NLP processing, model, training pipeline.
- [x] Trained model artifacts (`models/`).
- [x] Local deployment (Flask app in `app/`).
- [x] Exploratory and evaluation visuals (`visuals/`).
- [x] Capstone notebook with EDA, reasoning paragraphs, and project summary (`DeepCSAT_Capstone_Notebook.ipynb`).
- [ ] Notebook explanation video (15-25 minutes), to be recorded separately and linked in the submission dashboard.
- [ ] Google Drive upload with project link and video link submitted via the AlmaBetter submission dashboard.
- [ ] Google Colab notebook sharing permission set to "Anyone with the link can view."

---

## License

This project is for educational and analytical purposes, developed as part of the AlmaBetter Data Science and Machine Learning program.
