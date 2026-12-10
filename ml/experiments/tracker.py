from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import mlflow

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MLRUNS_DIR = ROOT_DIR / "mlruns"


def configure_mlflow(experiment_name: str = "sieve_ml1m_benchmarks") -> None:
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    artifacts_dir = MLRUNS_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    db_path = (MLRUNS_DIR / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")

    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifacts_dir.resolve().as_uri(),
        )
    mlflow.set_experiment(experiment_name)


@contextmanager
def start_sieve_run(
    run_name: str,
    params: Dict[str, Any],
    experiment_name: str = "sieve_ml1m_benchmarks",
    tags: Optional[Dict[str, str]] = None,
) -> Iterator[mlflow.ActiveRun]:
    """Context manager that logs standardized parameters and tags for Sieve runs."""
    configure_mlflow(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_params({k: str(v) for k, v in params.items()})
        yield run


def log_metrics_and_artifacts(
    metrics: Dict[str, float],
    artifact_paths: Optional[list[Path]] = None,
) -> None:
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    if artifact_paths:
        for p in artifact_paths:
            if p.exists():
                mlflow.log_artifact(str(p))