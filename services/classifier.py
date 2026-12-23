from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Default location for storing and loading the trained fallback classifier.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "syndrome_clf.joblib"

# Mapping from DataFrame symptom columns to short token prefixes for text features.
SYMPTOM_TOKENS = [
    ("rash", "rash"),
    ("bleeding", "bleed"),
    ("cough", "cough"),
    ("diarrhoea_or_vomiting", "diar"),
]


def feature_text(df: pd.DataFrame) -> pd.Series:
    """Convert diagnosis text, vitals, system, and symptoms into space-joined tokens."""
    # Clean text_norm safely so missing values become empty strings instead of "nan".
    text_part = df["text_norm"].fillna("").astype(str).str.strip().to_numpy()

    # Bin temperature into discrete tokens so a text model can use fever signals.
    temp = pd.to_numeric(df["temperature_c"], errors="coerce").to_numpy()
    temp_token = np.where(
        np.isnan(temp),
        "temp_na",
        np.where(temp >= 37.8, "temp_hi", "temp_ok"),
    )

    # Flag low platelets (<100,000) while keeping missing lab tests distinct.
    plt = pd.to_numeric(df["platelet_count"], errors="coerce").to_numpy()
    plt_token = np.where(
        np.isnan(plt),
        "plt_na",
        np.where(plt < 100000, "plt_low", "plt_ok"),
    )

    # Include medical system because vocabulary and coding habits vary by system.
    system_clean = df["system"].fillna("").astype(str).str.strip().str.lower()
    system_token = ("sys_" + system_clean).to_numpy()

    # Turn each binary symptom column into name_na, name_1, or name_0.
    symptom_arrays = []
    for col, prefix in SYMPTOM_TOKENS:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy()
        tokens = np.select(
            [values == 1, values == 0],
            [f"{prefix}_1", f"{prefix}_0"],
            default=f"{prefix}_na",
        )
        symptom_arrays.append(tokens)

    # Join all non-empty parts into one feature string per row.
    rows = []
    for row_parts in zip(text_part, temp_token, plt_token, system_token, *symptom_arrays):
        rows.append(" ".join(part for part in row_parts if part))

    return pd.Series(rows, index=df.index, dtype="string")


def train_classifier(df_labelled: pd.DataFrame) -> Pipeline:
    """Fit a TF-IDF + Logistic Regression pipeline on labelled visit records."""
    # Bundle vectorisation and classification in one Pipeline so training and
    # prediction always apply the exact same text preprocessing.
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=2000, C=5.0)),
        ]
    )

    features = feature_text(df_labelled)
    labels = df_labelled["true_syndrome"].astype(str)
    model.fit(features, labels)
    return model


def save_classifier(
    model: Pipeline, path: str | Path = DEFAULT_MODEL_PATH
) -> Path:
    """Persist a trained classifier pipeline to disk using joblib."""
    model_path = Path(path)
    # Create the target directory (e.g. models/) if it does not exist yet.
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model_path


def load_classifier(path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a previously saved classifier pipeline from disk."""
    return joblib.load(Path(path))


def map_with_classifier(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    """Keep high-confidence rule labels and fill uncertain rows with the classifier."""
    # Work on a copy so the caller's DataFrame is never modified in place.
    result = df.copy()

    # Start with the rule-based syndrome for every row.
    confident_mask = result["confident"].astype(bool)
    syndrome = result["rule_syndrome"].copy()

    # Only run the ML model on uncertain rows to keep rule trust and speed high.
    uncertain_mask = ~confident_mask
    if uncertain_mask.any():
        uncertain_features = feature_text(result.loc[uncertain_mask])
        syndrome.loc[uncertain_mask] = model.predict(uncertain_features)

    result["syndrome"] = syndrome.astype("string")
    return result
