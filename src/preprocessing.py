"""
preprocessing.py
================
Data loading, cleaning, and datetime feature extraction for the CSAT prediction project.

Author : Senior Deep Learning / NLP Engineer
Dataset: eCommerce Customer Support Data (Shopzilla)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load raw CSV data from disk.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe.
    """
    df = pd.read_csv(filepath, low_memory=False)
    print(f"[INFO] Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2. DATETIME PARSING HELPERS
# ---------------------------------------------------------------------------

def _safe_parse(series: pd.Series, fmt: str = None) -> pd.Series:
    """Parse a datetime series, coercing errors to NaT."""
    return pd.to_datetime(series, format=fmt, errors="coerce", dayfirst=True)


# ---------------------------------------------------------------------------
# 3. CLEANING
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
      - Drop duplicate rows
      - Parse datetime columns
      - Engineer response-time and delay features
      - Fill / drop residual NaNs

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe from load_data().

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe ready for feature engineering.
    """
    df = df.copy()

    # ── 3a. Remove exact duplicates ────────────────────────────────────────
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"[INFO] Removed {n_before - len(df):,} duplicate rows")

    # ── 3b. Standardise column names ──────────────────────────────────────
    df.columns = df.columns.str.strip()

    # ── 3c. Parse datetime columns ────────────────────────────────────────
    df["Issue_reported at"]    = _safe_parse(df["Issue_reported at"])
    df["issue_responded"]      = _safe_parse(df["issue_responded"])
    df["Survey_response_Date"] = _safe_parse(df["Survey_response_Date"])

    # ── 3d. Extract temporal features from Issue_reported ─────────────────
    df["report_hour"]    = df["Issue_reported at"].dt.hour
    df["report_day"]     = df["Issue_reported at"].dt.day
    df["report_weekday"] = df["Issue_reported at"].dt.dayofweek   # 0=Mon
    df["report_month"]   = df["Issue_reported at"].dt.month

    # ── 3e. Response-time in minutes ──────────────────────────────────────
    df["response_time_mins"] = (
        df["issue_responded"] - df["Issue_reported at"]
    ).dt.total_seconds() / 60.0

    # Clip extreme / negative values (data-entry errors)
    df["response_time_mins"] = df["response_time_mins"].clip(lower=0, upper=1440)

    # ── 3f. Survey lag (days between report and survey response) ──────────
    df["survey_lag_days"] = (
        df["Survey_response_Date"] - df["Issue_reported at"]
    ).dt.days.clip(lower=0, upper=60)

    # ── 3g. Clean text column ─────────────────────────────────────────────
    df["Customer Remarks"] = (
        df["Customer Remarks"]
        .fillna("no remarks")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # ── 3h. Fill numeric NaNs with median ─────────────────────────────────
    for col in ["Item_price", "connected_handling_time",
                "response_time_mins", "survey_lag_days"]:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)

    # ── 3i. Fill categorical NaNs ─────────────────────────────────────────
    for col in ["Customer_City", "Product_category"]:
        df[col].fillna("Unknown", inplace=True)

    print(f"[INFO] After cleaning: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"[INFO] Remaining NaNs:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    return df


# ---------------------------------------------------------------------------
# 3b. SINGLE-RECORD TEXT CLEANING (used by the Flask inference app)
# ---------------------------------------------------------------------------

def clean_text_single(text) -> str:
    """
    Clean a single raw 'Customer Remarks' string the same way clean_data()
    cleans the column during training. Used by app/app.py at inference time
    so that a single prediction request goes through identical preprocessing
    to the training pipeline.

    Parameters
    ----------
    text : str or None
        Raw customer remark text from a prediction request.

    Returns
    -------
    str
        Lower-cased, whitespace-stripped remark, defaulting to "no remarks"
        when the input is missing or empty.
    """
    if text is None:
        return "no remarks"
    text = str(text).strip()
    if text == "" or text.lower() in ("nan", "none"):
        return "no remarks"
    return text.lower()


# ---------------------------------------------------------------------------
# 4. QUICK SUMMARY
# ---------------------------------------------------------------------------

def describe_target(df: pd.DataFrame) -> None:
    """Print target distribution statistics."""
    print("\n── CSAT Score Distribution ──────────────────────")
    vc = df["CSAT Score"].value_counts().sort_index()
    for score, count in vc.items():
        bar = "█" * (count // 500)
        print(f"  Score {score} : {count:>6,}  {bar}")
    print(f"\n  Mean  : {df['CSAT Score'].mean():.3f}")
    print(f"  Std   : {df['CSAT Score'].std():.3f}")


# ---------------------------------------------------------------------------
# MAIN – standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    DATA_PATH = "../data/eCommerce_Customer_support_data.csv"
    df_raw    = load_data(DATA_PATH)
    df_clean  = clean_data(df_raw)
    describe_target(df_clean)
    df_clean.to_csv("../data/cleaned_data.csv", index=False)
    print("\n[INFO] Cleaned data saved to data/cleaned_data.csv")
