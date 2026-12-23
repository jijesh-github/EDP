from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold

from services.classifier import (
    DEFAULT_MODEL_PATH,
    feature_text,
    map_with_classifier,
    save_classifier,
    train_classifier,
)
from services.mapping import map_syndromes

# Fixed class order so tables and confusion matrices stay aligned across methods.
CLASSES = ["AFIR", "AFIH", "ENTERIC", "ILI", "NONE"]
PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed"
LABELS_PATH = PROJECT_ROOT / "syndrome_labels_sample.csv"


def find_latest_csv(folder: Path, pattern: str) -> Path | None:
    """Return the newest CSV matching pattern so reruns use the latest cleaned upload."""
    if not folder.exists():
        return None
    matches = sorted(folder.glob(pattern))
    if not matches:
        return None
    return matches[-1]


def print_report(name: str, y_true: pd.Series, y_pred: pd.Series) -> None:
    """Print overall accuracy, macro-F1, per-class metrics, and confusion matrix."""
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    metrics_df = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        },
        index=CLASSES,
    )
    cm_df = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=CLASSES),
        index=CLASSES,
        columns=CLASSES,
    )

    print(f"=== {name} ===")
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro-F1:         {macro_f1:.4f}")
    print("\nPer-class Precision / Recall / F1:")
    print(metrics_df.round(4).to_string())
    print("\nConfusion Matrix (rows = true, columns = predicted):")
    print(cm_df.to_string())
    print()


def main() -> None:
    # Load the latest cleaned OPD and AYUSH datasets with parsed visit dates.
    opd_path = find_latest_csv(PROCESSED_DIR, "*opd*.csv")
    ayush_path = find_latest_csv(PROCESSED_DIR, "*ayush*.csv")
    if opd_path is None or ayush_path is None:
        print(
            "Missing cleaned OPD/AYUSH CSV files in processed/. "
            "Start the API (uvicorn main:app --reload) and upload both files at "
            "POST /upload/csv (/docs) first."
        )
        return
    print(f"Loading OPD:   {opd_path}")
    print(f"Loading AYUSH: {ayush_path}")

    opd_df = pd.read_csv(opd_path, parse_dates=["visit_date"])
    ayush_df = pd.read_csv(ayush_path, parse_dates=["visit_date"])

    # Combine both systems and apply the deterministic rules before merging labels.
    combined = pd.concat([opd_df, ayush_df], ignore_index=True)
    mapped = map_syndromes(combined)

    if not LABELS_PATH.exists():
        print(f"Label file not found: {LABELS_PATH}")
        return

    labels_df = pd.read_csv(LABELS_PATH)

    # Match labels to cleaned records so every row has features, rule output, and truth.
    labelled = mapped.merge(
        labels_df[["record_id", "true_syndrome"]],
        on="record_id",
        how="inner",
    ).reset_index(drop=True)

    if labelled.empty:
        print("No matching record_id values found between labels and processed CSVs.")
        return

    print(f"Matched {len(labelled)} of {len(labels_df)} labelled records.\n")

    # Use stratified 5-fold CV so every fold keeps the same syndrome proportions.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    y_true = labelled["true_syndrome"].astype(str)
    rule_preds = labelled["rule_syndrome"].astype(str)
    clf_preds = pd.Series(index=labelled.index, dtype="string")
    hybrid_preds = pd.Series(index=labelled.index, dtype="string")

    for train_idx, val_idx in skf.split(labelled, y_true):
        train_df = labelled.iloc[train_idx]
        val_df = labelled.iloc[val_idx]

        # Fit strictly on the training fold so validation metrics stay unbiased.
        fold_model = train_classifier(train_df)
        fold_clf_pred = fold_model.predict(feature_text(val_df))
        fold_hybrid = map_with_classifier(val_df, fold_model)

        clf_preds.iloc[val_idx] = fold_clf_pred
        hybrid_preds.iloc[val_idx] = fold_hybrid["syndrome"]

    # Compare rules-only, classifier-only, and hybrid across all held-out predictions.
    print_report("Method (i): Rules Only", y_true, rule_preds)
    print_report("Method (ii): Classifier Only", y_true, clf_preds.astype(str))
    print_report("Method (iii): Hybrid (Rules + Classifier)", y_true, hybrid_preds.astype(str))

    # Show how often the rules fell back to the ML classifier.
    uncertain_count = int((~labelled["confident"]).sum())
    uncertain_share = uncertain_count / len(labelled) * 100
    print(
        f"Uncertain records (confident=False): {uncertain_count} / {len(labelled)} "
        f"({uncertain_share:.2f}%)"
    )

    # Check whether hybrid accuracy stays consistent across Allopathic and AYUSH records.
    is_allopathic = (
        labelled["system"].fillna("").astype(str).str.strip().str.casefold()
        == "allopathic"
    )
    allo_acc = accuracy_score(y_true[is_allopathic], hybrid_preds[is_allopathic])
    ayush_acc = accuracy_score(y_true[~is_allopathic], hybrid_preds[~is_allopathic])
    print(
        f"Hybrid accuracy (Allopathic, n={int(is_allopathic.sum())}): "
        f"{allo_acc:.4f} ({allo_acc * 100:.2f}%)"
    )
    print(
        f"Hybrid accuracy (AYUSH, n={int((~is_allopathic).sum())}):      "
        f"{ayush_acc:.4f} ({ayush_acc * 100:.2f}%)"
    )

    # Train one final model on all labelled records for production fallback use.
    final_model = train_classifier(labelled)
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    saved_path = save_classifier(final_model, DEFAULT_MODEL_PATH)
    print(f"\nSaved final model trained on all {len(labelled)} records to: {saved_path}")


if __name__ == "__main__":
    main()
