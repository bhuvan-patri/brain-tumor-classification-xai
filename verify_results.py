"""Recompute the reported ConvNeXt test accuracy from the saved predictions."""

import csv
from collections import Counter
from pathlib import Path

TEST_CSV = Path(__file__).with_name("results_test.csv")
LABELS = ("Glioma", "Meningioma", "No Tumor", "Pituitary")


def read_predictions(path):
    counts = Counter()
    filenames = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"filename", "true_class", "predicted_class"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError("Expected filename, true_class and predicted_class columns")
        for row in rows:
            name = (row["filename"] or "").strip()
            actual, predicted = row["true_class"], row["predicted_class"]
            if not name or name in filenames:
                raise ValueError(f"Row {rows.line_num} has a missing or duplicate filename")
            if actual not in LABELS or predicted not in LABELS:
                raise ValueError(f"Row {rows.line_num} has an unknown class")
            filenames.add(name)
            counts[actual, predicted] += 1
    if not counts:
        raise ValueError("No predictions found")
    return counts


def main():
    counts = read_predictions(TEST_CSV)
    total = sum(counts.values())
    correct = sum(counts[label, label] for label in LABELS)
    print(f"Correct predictions   {correct:,} / {total:,}")
    print(f"Test accuracy         {correct / total:.2%}")
    print(f"Misclassifications    {total - correct}")
    for (actual, predicted), count in sorted(counts.items()):
        if actual != predicted:
            print(f"  {actual} -> {predicted}   {count}")
    if (correct, total) != (1307, 1311):
        raise SystemExit("The counts differ from the published ConvNeXt test results.")


if __name__ == "__main__":
    main()
