"""
nlp_processing.py
=================
Full NLP pipeline for Customer Remarks:
  - Text cleaning / normalisation
  - Tokenisation, stopword removal, lemmatisation
  - TF-IDF vectorisation
  - TextBlob sentiment scores (polarity + subjectivity)
  - Combined NLP feature matrix

Author : Senior Deep Learning / NLP Engineer
"""

import re
import pickle
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer

# ── Optional: TextBlob ─────────────────────────────────────────────────────
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

# ── Optional: NLTK WordNetLemmatizer (runtime test) ───────────────────────
NLTK_AVAILABLE = False
_lemmatizer_nltk = None
try:
    from nltk.stem import WordNetLemmatizer
    _lem_test = WordNetLemmatizer()
    _lem_test.lemmatize("running")   # triggers corpus load
    _lemmatizer_nltk = _lem_test
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

TFIDF_MAX_FEATURES = 300
TFIDF_NGRAM_RANGE  = (1, 2)

# Built-in stopwords (no NLTK download needed)
STOP_WORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than","too",
    "very","s","t","can","will","just","don","should","now","d","ll","m","o","re",
    "ve","y","ain","aren","couldn","didn","doesn","hadn","hasn","haven","isn",
    "ma","mightn","mustn","needn","shan","shouldn","wasn","weren","won","wouldn",
    "shopzilla","app","service","please","thank","thanks","hello","hi","dear",
    "get","got","also","would","could","like","one","two","even","much","well",
    "via","use","used","using","make","made","want","need","lot","many","way",
}


# ---------------------------------------------------------------------------
# 1. TEXT CLEANING
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase, remove URLs / punctuation / numbers, collapse whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# 2. LEMMATISATION (no NLTK download required)
# ---------------------------------------------------------------------------

def _simple_lemmatize(word: str) -> str:
    """Rule-based lemmatisation — strips common English suffixes."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ves") and len(word) > 4:
        return word[:-3] + "f"
    for suffix in ("ing", "tion", "tions", "ed", "ers", "er", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[: -len(suffix)]
    return word


def tokenize_and_lemmatize(text: str) -> str:
    """Tokenise, remove stopwords, and lemmatise."""
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    if NLTK_AVAILABLE:
        tokens = [_lemmatizer_nltk.lemmatize(t) for t in tokens]
    else:
        tokens = [_simple_lemmatize(t) for t in tokens]
    return " ".join(tokens)


def preprocess_text_series(series: pd.Series) -> pd.Series:
    """Apply full text preprocessing pipeline to a pandas Series."""
    print("[NLP] Cleaning text ...")
    cleaned   = series.apply(clean_text)
    print("[NLP] Tokenising + lemmatising ...")
    processed = cleaned.apply(tokenize_and_lemmatize)
    return processed


# ---------------------------------------------------------------------------
# 3. SENTIMENT SCORING
# ---------------------------------------------------------------------------

def compute_sentiment(series: pd.Series) -> pd.DataFrame:
    """
    Compute polarity [-1,1] and subjectivity [0,1] via TextBlob.
    Falls back to zeros if TextBlob is unavailable.
    """
    if not TEXTBLOB_AVAILABLE:
        n = len(series)
        return pd.DataFrame({
            "sentiment_polarity":     np.zeros(n),
            "sentiment_subjectivity": np.zeros(n),
        })

    print("[NLP] Computing TextBlob sentiment ...")
    blobs        = series.apply(lambda t: TextBlob(str(t)))
    polarity     = blobs.apply(lambda b: b.sentiment.polarity)
    subjectivity = blobs.apply(lambda b: b.sentiment.subjectivity)
    return pd.DataFrame({
        "sentiment_polarity":     polarity.values,
        "sentiment_subjectivity": subjectivity.values,
    })


# ---------------------------------------------------------------------------
# 4. TF-IDF VECTORISATION
# ---------------------------------------------------------------------------

def fit_tfidf(
    processed_texts: pd.Series,
    max_features: int = TFIDF_MAX_FEATURES,
    ngram_range: tuple = TFIDF_NGRAM_RANGE,
) -> tuple:
    """Fit TF-IDF and return (matrix, vectorizer)."""
    print(f"[NLP] Fitting TF-IDF (max_features={max_features}) ...")
    vectorizer   = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=2,
    )
    tfidf_matrix = vectorizer.fit_transform(processed_texts).toarray()
    print(f"[NLP] TF-IDF matrix shape: {tfidf_matrix.shape}")
    return tfidf_matrix, vectorizer


def transform_tfidf(processed_texts: pd.Series,
                    vectorizer: TfidfVectorizer) -> np.ndarray:
    """Transform at inference time using a fitted vectoriser."""
    return vectorizer.transform(processed_texts).toarray()


# ---------------------------------------------------------------------------
# 5. COMBINED NLP FEATURE MATRIX
# ---------------------------------------------------------------------------

def build_nlp_features(
    raw_remarks: pd.Series,
    vectorizer: TfidfVectorizer = None,
    fit: bool = True,
) -> tuple:
    """
    Full NLP pipeline → concatenated TF-IDF + sentiment feature matrix.

    Returns
    -------
    (X_nlp, processed_texts, vectorizer)
    """
    processed = preprocess_text_series(raw_remarks)

    if fit:
        tfidf_matrix, vectorizer = fit_tfidf(processed)
    else:
        tfidf_matrix = transform_tfidf(processed, vectorizer)

    sentiment_df = compute_sentiment(raw_remarks)

    X_nlp = np.hstack([
        tfidf_matrix,
        sentiment_df[["sentiment_polarity", "sentiment_subjectivity"]].values,
    ]).astype(np.float32)

    print(f"[NLP] Final NLP feature matrix: {X_nlp.shape}")
    return X_nlp, processed, vectorizer


# ---------------------------------------------------------------------------
# 6. SAVE / LOAD
# ---------------------------------------------------------------------------

def save_nlp_artefacts(vectorizer: TfidfVectorizer,
                       model_dir: str = "../models") -> None:
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[INFO] TF-IDF vectoriser saved -> {path}")


def load_nlp_artefacts(model_dir: str = "../models") -> TfidfVectorizer:
    path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessing import load_data, clean_data

    DATA_PATH = "../data/eCommerce_Customer_support_data.csv"
    df_raw    = load_data(DATA_PATH)
    df_clean  = clean_data(df_raw)

    X_nlp, processed, vectorizer = build_nlp_features(
        df_clean["Customer Remarks"], fit=True
    )
    print("\nSample processed remark:", processed.iloc[100])
    print("NLP feature shape:", X_nlp.shape)
    save_nlp_artefacts(vectorizer)
