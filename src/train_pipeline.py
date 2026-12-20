"""
train_pipeline.py
=================
CSAT prediction pipeline. The data is split FIRST (70/10/20, stratified). Encoders,
scaler, TF-IDF vectoriser and agent statistics are learned on the training rows only.

Run from project root:  python src/train_pipeline.py
If data/eCommerce_Customer_support_data.csv (raw) is missing, data/cleaned_data.csv is used.
"""
import os, sys, json, pickle, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing       import load_data, clean_data, describe_target
from feature_engineering import run_feature_engineering, save_artefacts
from nlp_processing      import build_nlp_features, save_nlp_artefacts
from model               import (train_model, evaluate_model,
                                 plot_training_history, save_model, SEED)

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH     = os.path.join(BASE_DIR, "data", "eCommerce_Customer_support_data.csv")
CLEAN_PATH   = os.path.join(BASE_DIR, "data", "cleaned_data.csv")
MODEL_DIR    = os.path.join(BASE_DIR, "models")
VISUALS_DIR  = os.path.join(BASE_DIR, "visuals")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
MODEL_PATH   = os.path.join(MODEL_DIR, "csat_ann_model.keras")
for d in (MODEL_DIR, VISUALS_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)


def main():
    print("\n[1/6] Loading data ...")
    if os.path.exists(RAW_PATH):
        df = clean_data(load_data(RAW_PATH))
        df.to_csv(CLEAN_PATH, index=False)
    else:
        print("[INFO] Raw file not found, using data/cleaned_data.csv")
        df = pd.read_csv(CLEAN_PATH)
    describe_target(df)
    y = df["CSAT Score"].values

    print("\n[2/6] Splitting first (70/10/20, stratified) ...")
    idx = np.arange(len(df))
    tmp_i, te_i = train_test_split(idx, test_size=0.20, random_state=SEED, stratify=y)
    tr_i, va_i = train_test_split(tmp_i, test_size=0.10 / 0.80, random_state=SEED, stratify=y[tmp_i])
    df_tr, df_va, df_te = (df.iloc[i].reset_index(drop=True) for i in (tr_i, va_i, te_i))

    print("\n[3/6] Structured features (fit on train only) ...")
    Xs_tr, _, enc, scaler, agent_stats = run_feature_engineering(df_tr, fit=True)
    Xs_va = run_feature_engineering(df_va, encoders=enc, scaler=scaler, fit=False, agent_stats=agent_stats)[0]
    Xs_te = run_feature_engineering(df_te, encoders=enc, scaler=scaler, fit=False, agent_stats=agent_stats)[0]
    save_artefacts(enc, scaler, MODEL_DIR)
    with open(os.path.join(MODEL_DIR, "agent_stats.pkl"), "wb") as f:
        pickle.dump(agent_stats, f)

    print("\n[4/6] NLP features (TF-IDF fit on train only) ...")
    Xn_tr, _, vec = build_nlp_features(df_tr["Customer Remarks"], fit=True)
    Xn_va = build_nlp_features(df_va["Customer Remarks"], vectorizer=vec, fit=False)[0]
    Xn_te = build_nlp_features(df_te["Customer Remarks"], vectorizer=vec, fit=False)[0]
    save_nlp_artefacts(vec, MODEL_DIR)

    d_s, d_n = Xs_tr.shape[1], Xn_tr.shape[1]
    X = np.zeros((len(df), d_s + d_n), dtype=np.float32)
    X[tr_i] = np.hstack([Xs_tr, Xn_tr])
    X[va_i] = np.hstack([Xs_va, Xn_va])
    X[te_i] = np.hstack([Xs_te, Xn_te])
    print(f"[INFO] Combined X shape: {X.shape} (structured {d_s}, nlp {d_n})")
    with open(os.path.join(MODEL_DIR, "meta.pkl"), "wb") as f:
        pickle.dump({"input_dim": int(X.shape[1]), "n_struct": int(d_s), "n_nlp": int(d_n)}, f)

    print("\n[5/6] Training ANN ...")
    model, history, X_test, y_test_int = train_model(
        X, y, model_path=MODEL_PATH, split_idx=(tr_i, va_i, te_i))

    print("\n[6/6] Evaluating ...")
    metrics = evaluate_model(model, X_test, y_test_int, VISUALS_DIR)
    plot_training_history(history, VISUALS_DIR)
    save_model(model, MODEL_PATH)

    baseline = float((y_test_int == np.bincount(y_test_int).argmax()).mean())
    out = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating))}
    out.update({"test_rows": int(len(y_test_int)), "majority_baseline_accuracy": round(baseline, 4)})
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nRESULT", out)
    return model, metrics


if __name__ == "__main__":
    main()
