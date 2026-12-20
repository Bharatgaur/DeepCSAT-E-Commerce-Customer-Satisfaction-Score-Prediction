"""
feature_engineering.py
=======================
Encodes categorical variables, scales numerics, and assembles the
structured feature matrix (excluding NLP features handled separately).

Author : Senior Deep Learning / NLP Engineer
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

CATEGORICAL_COLS = [
    "channel_name",
    "category",
    "Sub-category",
    "Tenure Bucket",
    "Agent Shift",
]

NUMERIC_COLS = [
    "response_time_mins",
    "survey_lag_days",
    "report_hour",
    "report_day",
    "report_weekday",
    "report_month",
]

AGENT_AGG_COLS = ["Agent_name", "Supervisor", "Manager"]


# ---------------------------------------------------------------------------
# 1. AGENT PERFORMANCE FEATURES
# ---------------------------------------------------------------------------

def _compute_agent_features_LEAKY_DO_NOT_USE(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute historical mean CSAT per agent / supervisor / manager
    and the agent's ticket volume (proxy for experience).
    """
    df = df.copy()
    for col in AGENT_AGG_COLS:
        agg_col      = f"{col.lower().replace(' ', '_')}_mean_csat"
        df[agg_col]  = df.groupby(col)["CSAT Score"].transform("mean")
    df["agent_ticket_count"] = df.groupby("Agent_name")["CSAT Score"].transform("count")
    return df


# ---------------------------------------------------------------------------
# 2. RESPONSE-TIME BUCKETS (ordinal)
# ---------------------------------------------------------------------------

def bin_response_time(df: pd.DataFrame) -> pd.DataFrame:
    """Create ordinal response-time bucket: 0=Fast, 1=Normal, 2=Slow, 3=Very Slow."""
    df = df.copy()
    bins   = [-1, 5, 15, 60, 1441]
    labels = [0, 1, 2, 3]
    df["response_time_bucket"] = pd.cut(
        df["response_time_mins"], bins=bins, labels=labels
    ).astype(int)
    return df


# ---------------------------------------------------------------------------
# 3. PRICE BUCKET (only if item_price has enough data)
# ---------------------------------------------------------------------------

def bin_item_price(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin item price into quartile buckets 0-3.
    If too few non-null values, assign 0 to all rows.
    """
    df = df.copy()
    col = "Item_price"

    # Fill NaN with global median first
    median_price = df[col].median()
    if pd.isna(median_price):
        median_price = 0.0
    df[col] = df[col].fillna(median_price)

    non_null = df[col].replace(0, np.nan).dropna()

    if len(non_null) < 4:
        df["price_bucket"] = 0
    else:
        df["price_bucket"] = pd.qcut(
            df[col].rank(method="first"), q=4, labels=[0, 1, 2, 3]
        ).astype(int)

    return df


# ---------------------------------------------------------------------------
# 4. ENCODE CATEGORICALS
# ---------------------------------------------------------------------------

def encode_categoricals(
    df: pd.DataFrame,
    encoders: dict = None,
    fit: bool = True
) -> tuple:
    """Label-encode each categorical column."""
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        df[col] = df[col].fillna("Unknown").astype(str)

        if fit:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col])
            encoders[col]    = le
        else:
            le    = encoders[col]
            known = set(le.classes_)
            df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
            df[col + "_enc"] = le.transform(df[col])

    return df, encoders


# ---------------------------------------------------------------------------
# 5. SCALE NUMERICS
# ---------------------------------------------------------------------------

def scale_numerics(
    df: pd.DataFrame,
    scaler: StandardScaler = None,
    fit: bool = True
) -> tuple:
    """Standard-scale all numeric feature columns."""
    df = df.copy()
    cols_present = [c for c in NUMERIC_COLS if c in df.columns]

    # Ensure no NaN before scaling
    for c in cols_present:
        df[c] = df[c].fillna(df[c].median())

    if fit:
        scaler = StandardScaler()
        df[cols_present] = scaler.fit_transform(df[cols_present])
    else:
        df[cols_present] = scaler.transform(df[cols_present])

    return df, scaler


# ---------------------------------------------------------------------------
# 6. ASSEMBLE FEATURE MATRIX
# ---------------------------------------------------------------------------

def get_feature_columns() -> list:
    """Return ordered list of structured feature column names."""
    encoded_cats = [c + "_enc" for c in CATEGORICAL_COLS]
    agg_features = [
        "agent_name_mean_csat", "supervisor_mean_csat",
        "manager_mean_csat", "agent_ticket_count",
        "response_time_bucket", "price_bucket",
    ]
    return NUMERIC_COLS + encoded_cats + agg_features


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract final structured feature matrix as numpy array."""
    feature_cols = [c for c in get_feature_columns() if c in df.columns]
    X = df[feature_cols].fillna(0).values.astype(np.float32)
    return X


# ---------------------------------------------------------------------------
# 7. PIPELINE WRAPPER
# ---------------------------------------------------------------------------

def fit_agent_stats(df_train: pd.DataFrame) -> dict:
    """Statistics learned from the TRAINING rows only (no validation/test rows)."""
    stats = {
        "global_mean": float(df_train["CSAT Score"].mean()),
        "maps": {c: df_train.groupby(c)["CSAT Score"].mean().to_dict() for c in AGENT_AGG_COLS},
        "counts": df_train.groupby("Agent_name")["CSAT Score"].count().to_dict(),
    }
    price = df_train["Item_price"]
    stats["price_median"] = float(price.median())
    stats["price_cuts"] = [float(x) for x in price.fillna(stats["price_median"]).quantile([0.25, 0.5, 0.75])]
    return stats


def _agent_col_names() -> dict:
    return {c: f"{c.lower().replace(' ', '_')}_mean_csat" for c in AGENT_AGG_COLS}


def add_agent_features_oof(df: pd.DataFrame, stats: dict, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Training rows: agent/supervisor/manager mean CSAT from OTHER folds only,
    so a row's own score never enters its own feature."""
    from sklearn.model_selection import KFold
    df = df.reset_index(drop=True).copy()
    names = _agent_col_names()
    for new in names.values():
        df[new] = np.nan
    for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df):
        sub = df.iloc[tr]
        gm = float(sub["CSAT Score"].mean())
        for col, new in names.items():
            m = sub.groupby(col)["CSAT Score"].mean()
            df.loc[va, new] = df.iloc[va][col].map(m).fillna(gm).values
    df["agent_ticket_count"] = df["Agent_name"].map(stats["counts"]).fillna(0)
    return df


def apply_agent_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Validation / test / serving rows: use means learned on the training split."""
    df = df.reset_index(drop=True).copy()
    gm = stats["global_mean"]
    for col, new in _agent_col_names().items():
        df[new] = df[col].map(stats["maps"][col]).fillna(gm)
    df["agent_ticket_count"] = df["Agent_name"].map(stats["counts"]).fillna(0)
    return df


def bin_item_price_fixed(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Price bucket with cut points learned on the training split."""
    df = df.copy()
    price = df["Item_price"].fillna(stats["price_median"])
    df["Item_price"] = price
    df["price_bucket"] = np.digitize(price.values, stats["price_cuts"]).astype(int)
    return df


def run_feature_engineering(
    df: pd.DataFrame,
    encoders: dict = None,
    scaler: StandardScaler = None,
    fit: bool = True,
    agent_stats: dict = None,
) -> tuple:
    """Feature engineering. fit=True must be called on the TRAINING rows only;
    other splits use fit=False with the returned encoders, scaler and agent_stats.
    Returns (X, df_processed, encoders, scaler, agent_stats)."""
    if fit:
        agent_stats = fit_agent_stats(df)
        df = add_agent_features_oof(df, agent_stats)
    else:
        df = apply_agent_features(df, agent_stats)
    df = bin_response_time(df)
    df = bin_item_price_fixed(df, agent_stats)
    df, encoders = encode_categoricals(df, encoders=encoders, fit=fit)
    df, scaler   = scale_numerics(df, scaler=scaler, fit=fit)
    X            = build_feature_matrix(df)
    print(f"[INFO] Structured feature matrix shape: {X.shape}")
    return X, df, encoders, scaler, agent_stats


# ---------------------------------------------------------------------------
# 8. SAVE / LOAD ARTEFACTS
# ---------------------------------------------------------------------------

def save_artefacts(encoders: dict, scaler: StandardScaler,
                   model_dir: str = "../models") -> None:
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "encoders.pkl"), "wb") as f:
        pickle.dump(encoders, f)
    with open(os.path.join(model_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print(f"[INFO] Artefacts saved to {model_dir}/")


def load_artefacts(model_dir: str = "../models") -> tuple:
    with open(os.path.join(model_dir, "encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)
    with open(os.path.join(model_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return encoders, scaler


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import load_data, clean_data

    DATA_PATH = "../data/eCommerce_Customer_support_data.csv"
    df_raw    = load_data(DATA_PATH)
    df_clean  = clean_data(df_raw)

    X, df_fe, encoders, scaler, _ = run_feature_engineering(df_clean, fit=True)
    print(f"X shape: {X.shape}")
    print(f"Features: {get_feature_columns()}")
    save_artefacts(encoders, scaler)
