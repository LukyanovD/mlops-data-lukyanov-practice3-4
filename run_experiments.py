import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import joblib
from clearml import Dataset, OutputModel, Task

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42


def load_data(dataset_id, expected_hash):
    dataset = Dataset.get(dataset_id=dataset_id)
    if not dataset.is_final():
        raise RuntimeError("Dataset не финализирован")

    file = Path(dataset.get_local_copy()) / "wine.csv"
    actual_hash = hashlib.sha256(file.read_bytes()).hexdigest()

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"SHA-256 не совпал. Ожидался {expected_hash}, получен {actual_hash}"
        )

    return pd.read_csv(file)


def calculate_metrics(target, predictions):
    return {
        "accuracy": accuracy_score(target, predictions),
        "precision_weighted": precision_score(
            target, predictions, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            target, predictions, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(
            target, predictions, average="weighted", zero_division=0
        ),
    }


def publish_to_clearml(tracking_uri):
    verification_path = Path("verification.json")
    comparison_path = Path("comparison.csv")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))

    if not verification["predictions_match"] or not verification["required_logging_present"]:
        raise RuntimeError("Модель не прошла проверку")

    run_id = verification["run_id"]
    comparison = pd.read_csv(comparison_path)
    if comparison.iloc[0]["run_id"] != run_id:
        raise RuntimeError("Таблица сравнения и verification.json относятся к разным запускам")

    mlflow.set_tracking_uri(tracking_uri)
    run = mlflow.get_run(run_id)
    model = mlflow.sklearn.load_model(verification["model_uri"])
    model_path = Path("wine-model.joblib")
    joblib.dump(model, model_path)

    provenance = {
        "mlflow_run_id": run_id,
        "clearml_dataset_id": verification["dataset_id"],
        "dataset_sha256": verification["dataset_sha256"],
    }

    task = Task.init(
        project_name="MIIT/MLOps/practice_4/lukyanov",
        task_name="wine-best-model",
        reuse_last_task_id=False,
        auto_connect_frameworks=False,
        output_uri=True,
    )

    try:
        task.connect(run.data.params, name="model")
        task.connect(provenance, name="provenance")

        logger = task.get_logger()
        for name in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted"):
            logger.report_single_value(f"validation_{name}", run.data.metrics[name])
            logger.report_single_value(f"test_{name}", run.data.metrics[f"test_{name}"])

        artifacts = {
            "verification": verification_path,
            "comparison": comparison_path,
            "model": model_path,
        }
        for name, path in artifacts.items():
            uploaded = task.upload_artifact(
                name, artifact_object=str(path), wait_on_upload=True
            )
            if not uploaded:
                raise RuntimeError(f"Не удалось загрузить артефакт {name}")

        output_model = OutputModel(
            task=task,
            framework="scikit-learn",
            name="wine-random-forest",
        )
        output_model.update_labels({"class_0": 0, "class_1": 1, "class_2": 2})
        for key, value in provenance.items():
            output_model.set_metadata(key=key, value=value, v_type="str")

        output_model.update_weights(
            weights_filename=str(model_path),
            auto_delete_file=False,
            async_enable=False,
        )
        output_model.publish()

        print(f"ClearML Task ID: {task.id}")
        print(f"ClearML Model ID: {output_model.id}")
    finally:
        task.close()



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id")
    parser.add_argument("--sha256", type=str.lower)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument("--publish-clearml", action="store_true")
    args = parser.parse_args()

    if args.publish_clearml:
        publish_to_clearml(args.tracking_uri)
        return

    if not args.dataset_id or not args.sha256:
        parser.error("Для обучения нужны --dataset-id и --sha256")

    data = load_data(args.dataset_id, args.sha256)
    X = data.drop(columns="target")
    y = data["target"]

    X_remaining, X_test, y_remaining, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.25,
        stratify=y_remaining,
        random_state=SEED,
    )

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment("miit-mlops-practice-4-lukyanov")
    session_id = uuid4().hex

    configurations = [
        ("logreg-c-0.01", "logistic_regression", {"C": 0.01}),
        ("logreg-c-0.1", "logistic_regression", {"C": 0.1}),
        ("logreg-c-1", "logistic_regression", {"C": 1.0}),
        ("forest-depth-2", "random_forest", {"max_depth": 2, "n_estimators": 50}),
        ("forest-depth-4", "random_forest", {"max_depth": 4, "n_estimators": 100}),
        ("forest-depth-8", "random_forest", {"max_depth": 8, "n_estimators": 200}),
    ]

    trained = {}
    example = X_train.head(5)

    for name, family, config in configurations:
        params = {**config, "random_state": SEED}

        if family == "logistic_regression":
            params.update(solver="lbfgs", max_iter=1000)
            model = make_pipeline(StandardScaler(), LogisticRegression(**params))
            trusted_types = None
        else:
            model = RandomForestClassifier(**params)
            trusted_types = ["sklearn.tree._tree.Tree"]

        tags = {
            "model_family": family,
            "dataset_id": args.dataset_id,
            "dataset_sha256": args.sha256,
            "session_id": session_id,
        }
        logged_params = {"model_type": family, **params}

        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=name,
            tags=tags,
        ) as run:
            start = perf_counter()
            model.fit(X_train, y_train)
            training_seconds = perf_counter() - start

            validation_metrics = calculate_metrics(y_val, model.predict(X_val))
            validation_metrics["training_seconds"] = training_seconds

            mlflow.log_params(logged_params)
            mlflow.log_metrics(validation_metrics)
            mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(example, model.predict(example)),
                input_example=example,
                skops_trusted_types=trusted_types,
            )
            trained[run.info.run_id] = (model, logged_params, validation_metrics, tags)

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.session_id = '{session_id}'",
        order_by=["metrics.f1_weighted DESC", "attributes.run_id ASC"],
    )

    if len(runs) != len(configurations) or set(runs["run_id"]) != set(trained):
        raise RuntimeError("В MLflow найдены не все запуски текущей серии")

    for run_id, (_, params, metrics, tags) in trained.items():
        record = mlflow.get_run(run_id)
        info = mlflow.models.get_model_info(f"runs:/{run_id}/model")

        if (
            record.info.status != "FINISHED"
            or any(record.data.params.get(key) != str(value) for key, value in params.items())
            or not metrics.keys() <= record.data.metrics.keys()
            or any(record.data.tags.get(key) != value for key, value in tags.items())
            or info.signature is None
            or not info.saved_input_example_info
        ):
            raise RuntimeError(f"В run {run_id} записаны не все обязательные данные")

    comparison_columns = [
        "run_id",
        "tags.mlflow.runName",
        "tags.model_family",
        *sorted(column for column in runs.columns if column.startswith("params.")),
        "metrics.accuracy",
        "metrics.precision_weighted",
        "metrics.recall_weighted",
        "metrics.f1_weighted",
        "metrics.training_seconds",
    ]
    runs[comparison_columns].to_csv("comparison.csv", index=False)

    best_id = runs.iloc[0]["run_id"]
    best_model = trained[best_id][0]
    model_uri = f"runs:/{best_id}/model"
    loaded_model = mlflow.sklearn.load_model(model_uri)
    signature = mlflow.models.get_model_info(model_uri).signature
    predictions = loaded_model.predict(X_test)

    predictions_match = bool((best_model.predict(X_test) == predictions).all())
    if not predictions_match or signature.inputs.input_names() != list(X_test.columns):
        raise RuntimeError("Не совпали предсказания или имена входных столбцов")

    test_metrics = {
        f"test_{key}": value
        for key, value in calculate_metrics(y_test, predictions).items()
    }

    with mlflow.start_run(run_id=best_id):
        mlflow.log_metrics(test_metrics)
        recorded_metrics = mlflow.get_run(best_id).data.metrics
        if not all(recorded_metrics.get(key) == value for key, value in test_metrics.items()):
            raise RuntimeError("Test-метрики записались не полностью")

        verification = {
            "experiment_id": experiment.experiment_id,
            "run_id": best_id,
            "model_uri": model_uri,
            "dataset_id": args.dataset_id,
            "dataset_sha256": args.sha256,
            "input_columns": list(X_test.columns),
            "signature": signature.to_dict(),
            "predictions_match": predictions_match,
            "required_logging_present": True,
            "test_metrics": test_metrics,
        }
        Path("verification.json").write_text(
            json.dumps(verification, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact("verification.json")

    print(f"Train/validation/test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"Experiment ID: {experiment.experiment_id}")
    print(f"Best run ID: {best_id}")
    print(f"Validation F1: {runs.iloc[0]['metrics.f1_weighted']:.6f}")
    print(f"Test F1: {test_metrics['test_f1_weighted']:.6f}")


if __name__ == "__main__":
    main()