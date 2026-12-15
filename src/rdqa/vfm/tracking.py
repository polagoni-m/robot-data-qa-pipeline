"""MLflow setup for the VFM runs.

If MLFLOW_TRACKING_URI is set (e.g. the Compose MLflow server), runs go there. Otherwise a local SQLite
tracking store and artifact folder under data/mlflow are used, which also supports the model registry.
"""

from __future__ import annotations

import os
from pathlib import Path


def setup(settings, experiment: str) -> str:
    import mlflow

    if os.environ.get("MLFLOW_TRACKING_URI"):
        uri = os.environ["MLFLOW_TRACKING_URI"]
        artifacts = None
    else:
        root = Path(settings.data_dir) / "mlflow"
        root.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{root / 'mlflow.db'}"
        artifacts = (root / "artifacts").as_uri()
    mlflow.set_tracking_uri(uri)
    settings.mlflow_uri = uri
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifacts)
    mlflow.set_experiment(experiment)
    return uri
