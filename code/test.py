import argparse
import json
from pathlib import Path

from sklearn import metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OAPG outputs saved as per-sample JSON files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing OAPG output JSON files.",
    )
    return parser.parse_args()


def iter_prediction_files(data_folder: Path) -> list[Path]:
    return sorted(
        path
        for path in data_folder.glob("*.json")
        if not path.name.endswith("-config.json")
    )


def calculate_metrics(data_folder: Path):
    true_labels = []
    predicted_labels = []

    for file_path in iter_prediction_files(data_folder):
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        label = data.get("label")
        final_degree = data.get("final_degree")

        if label is None or final_degree is None:
            print(f"Skipping {file_path.name}: missing label or final_degree.")
            continue

        try:
            true_labels.append(int(label))
            predicted_labels.append(int(final_degree))
        except (TypeError, ValueError):
            print(f"Skipping {file_path.name}: label/final_degree is not an integer.")

    if not true_labels or not predicted_labels:
        print("No valid prediction files were found.")
        return None

    accuracy = metrics.accuracy_score(true_labels, predicted_labels)
    classification_report = metrics.classification_report(
        true_labels, predicted_labels, digits=4, zero_division=0
    )
    confusion_matrix = metrics.confusion_matrix(true_labels, predicted_labels)
    qwk_score = metrics.cohen_kappa_score(
        true_labels, predicted_labels, weights="quadratic"
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"QWK Score: {qwk_score:.4f}")
    print("\nClassification Report:")
    print(classification_report)
    print("Confusion Matrix:")
    print(confusion_matrix)

    return accuracy, classification_report, confusion_matrix, qwk_score


def main() -> None:
    args = parse_args()
    calculate_metrics(args.input_dir)


if __name__ == "__main__":
    main()
