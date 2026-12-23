from pathlib import Path
import pandas as pd

from services.mapping import map_syndromes

# Fixed class order so tables and confusion matrices always line up the same way.
CLASSES = ["AFIR", "AFIH", "ENTERIC", "ILI", "NONE"]
PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed"
LABELS_PATH = PROJECT_ROOT / "syndrome_labels_sample.csv"


def find_latest_csv(folder: Path, pattern: str) -> Path | None:
    """Return the newest CSV matching pattern so reruns pick up the latest upload."""
    if not folder.exists():
        return None
    matches = sorted(folder.glob(pattern))
    if not matches:
        return None
    return matches[-1]


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """Compute accuracy, per-class precision/recall/F1, and confusion matrix."""
    try:
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            precision_recall_fscore_support,
        )

        accuracy = float(accuracy_score(y_true, y_pred))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=CLASSES, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
        metrics_df = pd.DataFrame(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            },
            index=CLASSES,
        )
        cm_df = pd.DataFrame(cm, index=CLASSES, columns=CLASSES)
        return accuracy, metrics_df, cm_df

    except ImportError:
        # Fallback when scikit-learn is not installed so evaluation still runs cleanly.
        accuracy = float((y_true == y_pred).mean())
        cm_df = pd.crosstab(
            pd.Categorical(y_true, categories=CLASSES),
            pd.Categorical(y_pred, categories=CLASSES),
            dropna=False,
        )
        cm_df.index = CLASSES
        cm_df.columns = CLASSES

        rows = []
        for label in CLASSES:
            tp = int(cm_df.loc[label, label])
            predicted_total = int(cm_df[label].sum())
            actual_total = int(cm_df.loc[label].sum())
            precision = tp / predicted_total if predicted_total else 0.0
            recall = tp / actual_total if actual_total else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall)
                else 0.0
            )
            rows.append(
                {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": actual_total,
                }
            )
        metrics_df = pd.DataFrame(rows, index=CLASSES)
        return accuracy, metrics_df, cm_df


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

    # Combine both systems so all labeled record_ids can be evaluated in one pass.
    combined = pd.concat([opd_df, ayush_df], ignore_index=True)
    mapped = map_syndromes(combined)

    # Load ground-truth labels and verify the file exists before merging.
    if not LABELS_PATH.exists():
        print(f"Label file not found: {LABELS_PATH}")
        return

    labels_df = pd.read_csv(LABELS_PATH)

    # Match predictions to labeled rows using record_id.
    merged = labels_df.merge(
        mapped[["record_id", "rule_syndrome"]],
        on="record_id",
        how="inner",
    )

    if merged.empty:
        print("No matching record_id values found between labels and processed CSVs.")
        return

    print(f"Matched {len(merged)} of {len(labels_df)} labeled records.\n")

    y_true = merged["true_syndrome"].astype(str)
    y_pred = merged["rule_syndrome"].astype(str)

    accuracy, metrics_df, cm_df = compute_metrics(y_true, y_pred)

    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n")
    print("Per-class Precision / Recall / F1:")
    print(metrics_df.round(4).to_string())
    print("\nConfusion Matrix (rows = true, columns = predicted):")
    print(cm_df.to_string())


if __name__ == "__main__":
    main()
