"""Data loading and preprocessing component for the Iris dataset."""

from pathlib import Path
from typing import Dict, Any
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_and_split_data(
    output_path: str = "artifacts/iris_splits.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Load the scikit-learn Iris dataset and create stratified train/test splits."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )

    payload = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(iris.feature_names),
        "target_names": list(iris.target_names),
        "test_size": test_size,
        "random_state": random_state,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, out_file)
    return payload
