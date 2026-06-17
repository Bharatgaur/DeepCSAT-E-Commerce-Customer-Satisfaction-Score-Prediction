"""
train_pipeline.py
=================
End-to-end CSAT prediction pipeline:
  1. Load & preprocess data
  2. Feature engineering (structured)
  3. NLP processing (Customer Remarks)
  4. Combine features
  5. Train ANN
  6. Evaluate & plot
  7. Save all artefacts

Run from project root: python src/train_pipeline.py
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Allow relative imports when run as script
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import pickle

from preprocessing       import load_data, clean_data, describe_target
from feature_engineering import (run_feature_engineering, save_artefacts,
                                  get_feature_columns)
from nlp_processing      import build_nlp_features, save_nlp_artefacts
from model               import (train_model, evaluate_model,
                                  plot_training_history, save_model)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "eCommerce_Customer_support_data.csv")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
MODEL_PATH  = os.path.join(MODEL_DIR, "csat_ann_model.keras")

os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(VISUALS_DIR, exist_ok=True)


def main():
    print("\n" + "="*60)
    print("  CSAT PREDICTION – END-TO-END TRAINING PIPELINE")
    print("="*60)

    # ── Step 1: Load & clean ───────────────────────────────────────────────
    print("\n[1/6] Data Loading & Preprocessing …")
    df_raw   = load_data(DATA_PATH)
    df_clean = clean_data(df_raw)
    describe_target(df_clean)

    # Save cleaned data
    clean_path = os.path.join(BASE_DIR, "data", "cleaned_data.csv")
    df_clean.to_csv(clean_path, index=False)
    print(f"[INFO] Cleaned data → {clean_path}")

    # ── Step 2: Feature engineering ───────────────────────────────────────
    print("\n[2/6] Feature Engineering …")
    X_struct, df_fe, encoders, scaler = run_feature_engineering(
        df_clean, fit=True
    )
    save_artefacts(encoders, scaler, MODEL_DIR)

    # ── Step 3: NLP processing ────────────────────────────────────────────
    print("\n[3/6] NLP Processing (TF-IDF + Sentiment) …")
    X_nlp, processed_texts, vectorizer = build_nlp_features(
        df_clean["Customer Remarks"], fit=True
    )
    save_nlp_artefacts(vectorizer, MODEL_DIR)

    # Save processed texts for inspection
    df_clean["processed_remarks"] = processed_texts

    # ── Step 4: Combine features ──────────────────────────────────────────
    print("\n[4/6] Combining Structured + NLP Features …")
    X_combined = np.hstack([X_struct, X_nlp]).astype(np.float32)
    y          = df_clean["CSAT Score"].values
    print(f"[INFO] Combined X shape: {X_combined.shape}")
    print(f"[INFO] y shape         : {y.shape}")

    # Save combined feature dim for Flask app
    meta = {"input_dim": int(X_combined.shape[1]),
            "n_struct":  int(X_struct.shape[1]),
            "n_nlp":     int(X_nlp.shape[1])}
    with open(os.path.join(MODEL_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    # ── Step 5: Train ANN ─────────────────────────────────────────────────
    print("\n[5/6] Training ANN …")
    model, history, X_test, y_test_int = train_model(
        X_combined, y, model_path=MODEL_PATH
    )

    # ── Step 6: Evaluate & save plots ─────────────────────────────────────
    print("\n[6/6] Evaluating Model …")
    metrics = evaluate_model(model, X_test, y_test_int, VISUALS_DIR)
    plot_training_history(history, VISUALS_DIR)
    save_model(model, MODEL_PATH)

    print("\n" + "="*60)
    print(f"  PIPELINE COMPLETE")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print("="*60 + "\n")

    return model, metrics


if __name__ == "__main__":
    main()
