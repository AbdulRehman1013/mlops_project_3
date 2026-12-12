"""Kubeflow Pipelines v2 SDK definition for the Iris classification workflow."""

from pathlib import Path
from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=["scikit-learn>=1.4.0", "joblib>=1.3.0"],
)
def load_and_preprocess_iris(
    test_size: float,
    random_state: int,
    train_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
) -> None:
    """Load the Iris dataset and save stratified train/test splits."""
    import joblib
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )
    joblib.dump(
        {"X": X_train, "y": y_train, "target_names": list(iris.target_names)},
        train_dataset.path,
    )
    joblib.dump(
        {"X": X_test, "y": y_test, "target_names": list(iris.target_names)},
        test_dataset.path,
    )


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=["scikit-learn>=1.4.0", "joblib>=1.3.0"],
)
def train_iris_model(
    train_dataset: Input[Dataset],
    n_estimators: int,
    max_depth: int,
    random_state: int,
    model_artifact: Output[Model],
) -> None:
    """Train StandardScaler + RandomForestClassifier on the Iris training split."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    data = joblib.load(train_dataset.path)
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
    pipeline.fit(data["X"], data["y"])
    joblib.dump(
        {"model": pipeline, "target_names": data["target_names"]},
        model_artifact.path,
    )


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=["scikit-learn>=1.4.0", "joblib>=1.3.0"],
)
def evaluate_iris_model(
    test_dataset: Input[Dataset],
    model_artifact: Input[Model],
    metrics: Output[Metrics],
) -> float:
    """Evaluate the trained Iris model on the test split and log metrics."""
    import joblib
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    test_data = joblib.load(test_dataset.path)
    loaded = joblib.load(model_artifact.path)
    model = loaded["model"]

    y_pred = model.predict(test_data["X"])
    acc = float(accuracy_score(test_data["y"], y_pred))
    prec = float(precision_score(test_data["y"], y_pred, average="macro"))
    rec = float(recall_score(test_data["y"], y_pred, average="macro"))
    f1 = float(f1_score(test_data["y"], y_pred, average="macro"))

    metrics.log_metric("accuracy", acc)
    metrics.log_metric("precision_macro", prec)
    metrics.log_metric("recall_macro", rec)
    metrics.log_metric("f1_macro", f1)
    return acc


@dsl.pipeline(
    name="iris-mlops-pipeline",
    description="End-to-end Iris data loading, training, and evaluation pipeline.",
)
def iris_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    max_depth: int = 4,
) -> None:
    """Compile-ready Kubeflow pipeline for Iris classification."""
    load_task = load_and_preprocess_iris(
        test_size=test_size,
        random_state=random_state,
    )
    train_task = train_iris_model(
        train_dataset=load_task.outputs["train_dataset"],
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    evaluate_iris_model(
        test_dataset=load_task.outputs["test_dataset"],
        model_artifact=train_task.outputs["model_artifact"],
    )


def compile_pipeline(output_path: str = "pipeline/iris_pipeline.yaml") -> None:
    """Compile the Kubeflow pipeline definition to YAML."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=iris_pipeline,
        package_path=str(out),
    )
    print(f"Compiled Kubeflow pipeline to {out}")


if __name__ == "__main__":
    compile_pipeline()
