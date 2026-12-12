"""End-to-end Iris training, evaluation, and MLflow registration runner."""

import argparse
import json
from pathlib import Path
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.data_loader import load_and_split_data
from src.evaluate import evaluate_model
from src.train import train_model


def run_all(
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    max_depth: int = 4,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "iris-classification",
    registered_model_name: str = "IrisClassifier",
) -> None:
    """Execute data loading, training, evaluation, and MLflow registration."""
    splits = load_and_split_data(
        output_path="artifacts/iris_splits.joblib",
        test_size=test_size,
        random_state=random_state,
    )
    model = train_model(
        splits=splits,
        model_output_path="artifacts/iris_model.joblib",
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    metrics = evaluate_model(
        model=model,
        splits=splits,
        metrics_output_path="artifacts/metrics.json",
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="iris-rf-run") as run:
        mlflow.log_params(
            {
                "dataset": "sklearn.datasets.load_iris",
                "test_size": test_size,
                "random_state": random_state,
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "train_samples": metrics["train_samples"],
                "test_samples": metrics["test_samples"],
            }
        )
        mlflow.log_metrics(
            {
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
            }
        )
        mlflow.log_artifact("artifacts/metrics.json", artifact_path="evaluation")
        mlflow.log_artifact("artifacts/iris_model.joblib", artifact_path="model_joblib")

        signature = infer_signature(splits["X_train"], model.predict(splits["X_train"]))
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            registered_model_name=registered_model_name,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        client = MlflowClient(tracking_uri=tracking_uri)
        versions = client.search_model_versions(f"name='{registered_model_name}'")
        latest_version = max(versions, key=lambda v: int(v.version))

        # Set modern alias 'production' and also transition stage if supported
        client.set_registered_model_alias(
            name=registered_model_name,
            alias="production",
            version=latest_version.version,
        )
        stage_status = "alias=production"
        try:
            client.transition_model_version_stage(
                name=registered_model_name,
                version=latest_version.version,
                stage="Production",
                archive_existing_versions=True,
            )
            updated = client.get_model_version(
                name=registered_model_name,
                version=latest_version.version,
            )
            stage_status = f"stage={updated.current_stage}, alias=production"
        except Exception as exc:
            stage_status = f"alias=production (stage transition skipped: {exc})"

        summary = {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "registered_model_name": registered_model_name,
            "model_version": latest_version.version,
            "model_status": stage_status,
            "metrics": {
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
            },
        }
        Path("artifacts/mlflow_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Iris MLOps pipeline")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    args = parser.parse_args()

    run_all(
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        tracking_uri=args.tracking_uri,
    )
