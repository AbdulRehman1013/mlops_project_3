"""Model training component for the Iris classifier."""

from pathlib import Path
from typing import Any, Dict
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_model(
    splits: Dict[str, Any],
    model_output_path: str = "artifacts/iris_model.joblib",
    n_estimators: int = 100,
    max_depth: int = 4,
    random_state: int = 42,
) -> Pipeline:
    """Train a StandardScaler + RandomForestClassifier pipeline on Iris data."""
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(splits["X_train"], splits["y_train"])

    out_file = Path(model_output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "feature_names": splits["feature_names"],
            "target_names": splits["target_names"],
        },
        out_file,
    )
    return pipeline
