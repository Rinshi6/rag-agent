from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import mlflow
from mlflow.tracking import MlflowClient

from app.config.settings import settings

MAX_MLFLOW_TEXT_LENGTH = 6000


class MLflowService:
    def __init__(self):
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self.client = MlflowClient()
        self.experiment_id = self._get_or_create_experiment_id()

    def log_run(self, **kwargs):
        with mlflow.start_run(experiment_id=self.experiment_id):
            for key, value in kwargs.items():
                mlflow.log_param(key, value)

    def log_generation(self, *, prompt_name: str, prompt: str, response: str, usage_info: dict | None = None, session_id: str | None = None, sources: list | None = None):
        with mlflow.start_run(experiment_id=self.experiment_id, run_name=f"{prompt_name}-{session_id or 'default'}"):
            mlflow.log_param("prompt_name", prompt_name)
            mlflow.log_param("session_id", session_id or "default")
            mlflow.log_param("source_count", len(sources or []))
            mlflow.set_tag("prompt", self._truncate_text(prompt))
            mlflow.set_tag("response", self._truncate_text(response))
            if usage_info:
                for key, value in usage_info.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(key, value)

    def _get_or_create_experiment_id(self) -> str:
        artifact_uri = self._artifact_uri_from_tracking_uri()
        experiment = self.client.get_experiment_by_name(settings.mlflow_experiment_name)
        if experiment is None:
            return self.client.create_experiment(settings.mlflow_experiment_name, artifact_location=artifact_uri)

        if artifact_uri is not None and not self._can_use_artifact_location(experiment.artifact_location):
            self._repair_sql_experiment_artifact_location(experiment.experiment_id, artifact_uri)
            experiment = self.client.get_experiment(experiment.experiment_id)

        return experiment.experiment_id

    def _artifact_uri_from_tracking_uri(self) -> str | None:
        tracking_path = self._local_path_from_uri(settings.mlflow_tracking_uri)
        if tracking_path is None:
            return None

        if tracking_path.suffix:
            artifact_path = tracking_path.with_suffix("")
        else:
            artifact_path = tracking_path
        artifact_path = artifact_path.resolve()
        artifact_path.mkdir(parents=True, exist_ok=True)
        return artifact_path.as_uri()

    def _can_use_artifact_location(self, artifact_location: str) -> bool:
        artifact_path = self._local_path_from_uri(artifact_location)
        if artifact_path is None:
            return True
        try:
            artifact_path.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        return artifact_path.is_dir()

    def _local_path_from_uri(self, uri: str) -> Path | None:
        parsed = urlparse(uri)
        if parsed.scheme == "file":
            return Path(url2pathname(unquote(parsed.path)))
        if "://" not in uri:
            return Path(uri)
        return None

    def _repair_sql_experiment_artifact_location(self, experiment_id: str, artifact_uri: str) -> None:
        if artifact_uri is None:
            raise RuntimeError("MLflow artifact location is not usable and could not be derived from MLFLOW_TRACKING_URI")

        from sqlalchemy import create_engine, text

        engine = create_engine(settings.mlflow_tracking_uri)
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE experiments
                    SET artifact_location = :artifact_location
                    WHERE experiment_id = :experiment_id
                    """
                ),
                {"artifact_location": artifact_uri, "experiment_id": int(experiment_id)},
            )

    def _truncate_text(self, value: str) -> str:
        if len(value) <= MAX_MLFLOW_TEXT_LENGTH:
            return value
        return value[:MAX_MLFLOW_TEXT_LENGTH]
