"""Model evaluation component for the Iris classifier."""

import json
from pathlib import Path
from typing import Any, Dict
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    model: Any,
    splits: Dict[str, Any],
    metrics_output_path: str = "artifacts/metrics.json",
) -> Dict[str, Any]:
    """Evaluate trained model on the Iris test split and save real metrics."""
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    target_names = splits["target_names"]

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "test_samples": int(len(y_test)),
        "train_samples": int(len(splits["y_train"])),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=target_names, output_dict=True
        ),
    }

    out_file = Path(metrics_output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
