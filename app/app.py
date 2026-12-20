"""
app.py  –  Flask Deployment for CSAT Prediction
================================================
Run:  python app/app.py
Then: http://localhost:5000
"""

import os, sys, pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from flask import Flask, request, jsonify, render_template_string
import tensorflow as tf
from tensorflow import keras

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "csat_ann_model.keras")

# ── Load artefacts ─────────────────────────────────────────────────────────
model     = keras.models.load_model(MODEL_PATH)
with open(os.path.join(MODEL_DIR, "encoders.pkl"),       "rb") as f: encoders   = pickle.load(f)
with open(os.path.join(MODEL_DIR, "scaler.pkl"),         "rb") as f: scaler     = pickle.load(f)
with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"),"rb") as f: vectorizer = pickle.load(f)
with open(os.path.join(MODEL_DIR, "meta.pkl"),            "rb") as f: meta       = pickle.load(f)

with open(os.path.join(MODEL_DIR, "agent_stats.pkl"), "rb") as f: agent_stats = pickle.load(f)
print(f"[APP] Model loaded | Input dim: {meta['input_dim']}")

# ── Import pipeline helpers ────────────────────────────────────────────────
from preprocessing       import clean_text_single
from feature_engineering import run_feature_engineering, CATEGORICAL_COLS, NUMERIC_COLS
from nlp_processing      import preprocess_text_series, transform_tfidf, compute_sentiment

import re
import pandas as pd

def preprocess_single(data: dict) -> np.ndarray:
    """Transform a single prediction request into model input vector."""
    df = pd.DataFrame([data])

    # ── Datetime engineering ─────────────────────────────────────────────
    def _safe_parse(series):
        # ISO strings (YYYY-MM-DD HH:MM) are unambiguous; dayfirst=True would swap day and month
        return pd.to_datetime(series, errors="coerce")
    df["Issue_reported at"]    = _safe_parse(pd.Series([data.get("Issue_reported at","2023-08-01 10:00")]))
    df["issue_responded"]      = _safe_parse(pd.Series([data.get("issue_responded","2023-08-01 10:15")]))
    df["Survey_response_Date"] = _safe_parse(pd.Series([data.get("Survey_response_Date","2023-08-02")]))

    df["report_hour"]    = df["Issue_reported at"].dt.hour.fillna(10)
    df["report_day"]     = df["Issue_reported at"].dt.day.fillna(1)
    df["report_weekday"] = df["Issue_reported at"].dt.dayofweek.fillna(0)
    df["report_month"]   = df["Issue_reported at"].dt.month.fillna(8)
    df["response_time_mins"] = (
        (df["issue_responded"] - df["Issue_reported at"]).dt.total_seconds() / 60
    ).clip(0, 1440).fillna(10)
    df["survey_lag_days"] = (
        (df["Survey_response_Date"] - df["Issue_reported at"]).dt.days
    ).clip(0, 60).fillna(1)
    # RESPONSE_TIME_OVERRIDE: use the value from the request when it is given
    if data.get("response_time_mins") is not None:
        df["response_time_mins"] = float(min(max(float(data["response_time_mins"]), 0), 1440))
    df["Item_price"]              = float(data.get("Item_price", agent_stats["price_median"]))
    df["connected_handling_time"] = float(data.get("connected_handling_time", 427))
    # Agent statistics come from the TRAINING data only (models/agent_stats.pkl).
    # Unknown or missing names fall back to the global training mean and a count of 0.
    gm = agent_stats["global_mean"]
    for col, new in [("Agent_name", "agent_name_mean_csat"),
                     ("Supervisor", "supervisor_mean_csat"),
                     ("Manager", "manager_mean_csat")]:
        df[new] = agent_stats["maps"][col].get(str(data.get(col, "")), gm)
    df["agent_ticket_count"]   = agent_stats["counts"].get(str(data.get("Agent_name", "")), 0)
    # same bins as training: (-1,5], (5,15], (15,60], (60,1441]
    df["response_time_bucket"] = int(np.searchsorted([5, 15, 60], float(df["response_time_mins"].iloc[0]), side="left"))
    df["price_bucket"]         = int(np.digitize([float(df["Item_price"].iloc[0])], agent_stats["price_cuts"])[0])

    # ── Encode categoricals ──────────────────────────────────────────────
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)
        if col in encoders:
            le    = encoders[col]
            known = set(le.classes_)
            df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
            df[col + "_enc"] = le.transform(df[col])
        else:
            df[col + "_enc"] = 0

    # ── Scale numerics ───────────────────────────────────────────────────
    nc = [c for c in NUMERIC_COLS if c in df.columns]
    df[nc] = scaler.transform(df[nc].fillna(0))

    # ── Structured feature vector ────────────────────────────────────────
    from feature_engineering import get_feature_columns
    feat_cols = [c for c in get_feature_columns() if c in df.columns]
    X_struct  = df[feat_cols].fillna(0).values.astype(np.float32)

    # ── NLP features ────────────────────────────────────────────────────
    remark   = pd.Series([str(data.get("Customer Remarks", "no remarks"))])
    proc     = preprocess_text_series(remark.str.strip().str.lower())
    tfidf_m  = transform_tfidf(proc, vectorizer)
    sent_df  = compute_sentiment(remark)
    X_nlp    = np.hstack([tfidf_m, sent_df.values]).astype(np.float32)

    X = np.hstack([X_struct, X_nlp]).astype(np.float32)

    # ── Pad / trim to expected dim ───────────────────────────────────────
    exp_dim = meta["input_dim"]
    if X.shape[1] < exp_dim:
        X = np.pad(X, ((0,0),(0, exp_dim - X.shape[1])))
    elif X.shape[1] > exp_dim:
        X = X[:, :exp_dim]

    return X


# ── Flask App ──────────────────────────────────────────────────────────────
app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
  <title>CSAT Predictor – Shopzilla</title>
  <style>
    body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; margin: 0; }
    .container { max-width: 700px; margin: 40px auto; background: white; border-radius: 12px; padding: 36px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
    h1 { color: #2d3748; margin-bottom: 4px; }
    .subtitle { color: #718096; margin-bottom: 28px; font-size: 0.9em; }
    label { font-weight: 600; color: #4a5568; display: block; margin-bottom: 4px; margin-top: 16px; }
    input, select, textarea { width: 100%; padding: 10px 12px; border: 1.5px solid #e2e8f0; border-radius: 8px; font-size: 14px; box-sizing: border-box; }
    textarea { height: 80px; resize: vertical; }
    button { width: 100%; margin-top: 24px; padding: 14px; background: #4299e1; color: white; font-size: 16px; font-weight: 600; border: none; border-radius: 8px; cursor: pointer; transition: 0.2s; }
    button:hover { background: #2b6cb0; }
    .result { margin-top: 24px; padding: 20px; border-radius: 10px; text-align: center; display: none; }
    .score-box { font-size: 64px; font-weight: 800; line-height: 1; }
    .score-label { font-size: 18px; margin-top: 8px; font-weight: 600; }
    .probs { margin-top: 16px; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
    .prob-pill { padding: 4px 12px; border-radius: 20px; font-size: 12px; background: rgba(255,255,255,0.3); }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>🛍️ CSAT Predictor</h1>
    <p class="subtitle">Shopzilla Customer Satisfaction Score Prediction · Deep Learning ANN</p>

    <div class="grid">
      <div>
        <label>Channel</label>
        <select id="channel">
          <option>Inbound</option><option>Outcall</option><option>Email</option>
        </select>
      </div>
      <div>
        <label>Category</label>
        <select id="category">
          <option>Order Related</option><option>Product Queries</option><option>Returns</option><option>Complaints</option>
        </select>
      </div>
      <div>
        <label>Sub-category</label>
        <input id="subcategory" value="Installation/demo">
      </div>
      <div>
        <label>Tenure Bucket</label>
        <select id="tenure">
          <option>On Job Training</option><option>>90</option><option>30-60</option><option>60-90</option>
        </select>
      </div>
      <div>
        <label>Agent Shift</label>
        <select id="shift">
          <option>Morning</option><option>Evening</option><option>Night</option>
        </select>
      </div>
      <div>
        <label>Response Time (mins)</label>
        <input id="resp_time" type="number" value="15" min="0" max="1440">
      </div>
    </div>

    <label>Customer Remarks</label>
    <textarea id="remarks" placeholder="Enter customer feedback here…">Very good service, resolved quickly!</textarea>

    <button onclick="predict()">🔮 Predict CSAT Score</button>

    <div class="result" id="result">
      <div class="score-box" id="score-display"></div>
      <div class="score-label" id="score-label"></div>
      <div class="probs" id="prob-display"></div>
    </div>
  </div>

  <script>
    const colors = {'1':'#e53e3e','2':'#ed8936','3':'#ecc94b','4':'#48bb78','5':'#4299e1'};
    const labels = {'1':'Very Dissatisfied 😞','2':'Dissatisfied 😕','3':'Neutral 😐','4':'Satisfied 😊','5':'Very Satisfied 🌟'};

    async function predict() {
      const data = {
        channel_name: document.getElementById('channel').value,
        category: document.getElementById('category').value,
        'Sub-category': document.getElementById('subcategory').value,
        'Tenure Bucket': document.getElementById('tenure').value,
        'Agent Shift': document.getElementById('shift').value,
        response_time_mins: parseFloat(document.getElementById('resp_time').value),
        'Customer Remarks': document.getElementById('remarks').value,
      };
      const res = await fetch('/predict', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data) });
      const json = await res.json();
      const score = json.predicted_csat.toString();
      const el = document.getElementById('result');
      el.style.display = 'block';
      el.style.background = colors[score] + '22';
      el.style.border = `2px solid ${colors[score]}`;
      document.getElementById('score-display').innerText = '⭐'.repeat(parseInt(score));
      document.getElementById('score-display').style.color = colors[score];
      document.getElementById('score-label').innerText = `CSAT Score ${score} – ${labels[score]}`;
      const probDiv = document.getElementById('prob-display');
      probDiv.innerHTML = Object.entries(json.class_probabilities)
        .map(([k,v]) => `<span class="prob-pill">Score ${k}: ${(v*100).toFixed(1)}%</span>`).join('');
    }
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data    = request.get_json()
        X       = preprocess_single(data)
        probs   = model.predict(X, verbose=0)[0]
        pred    = int(probs.argmax()) + 1      # 0-indexed → 1-5
        return jsonify({
            "predicted_csat": pred,
            "confidence": round(float(probs.max()), 4),
            "class_probabilities": {
                str(i+1): round(float(p), 4) for i, p in enumerate(probs)
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "CSAT_ANN", "input_dim": meta["input_dim"]})


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  CSAT Predictor Flask App")
    print("  URL: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
