"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # storage: "s3" (MinIO / any S3 endpoint) or "local" (directory, used by tests and CI smoke runs)
    storage_backend: str = field(default_factory=lambda: _env("RDQA_STORAGE", "s3"))
    s3_endpoint: str = field(default_factory=lambda: _env("RDQA_S3_ENDPOINT", "http://localhost:19000"))
    s3_access_key: str = field(default_factory=lambda: _env("RDQA_S3_ACCESS_KEY", "rdqaadmin"))
    s3_secret_key: str = field(default_factory=lambda: _env("RDQA_S3_SECRET_KEY", "rdqa-secret-key"))
    bucket: str = field(default_factory=lambda: _env("RDQA_BUCKET", "rdqa-raw"))
    local_store: Path = field(default_factory=lambda: Path(_env("RDQA_LOCAL_STORE", str(REPO_ROOT / "data" / "store"))))
    # catalog: any SQLAlchemy URL (PostgreSQL in the stack, SQLite in tests)
    db_url: str = field(
        default_factory=lambda: _env("RDQA_DB_URL", "postgresql+psycopg://rdqa:rdqa@localhost:15433/rdqa")
    )
    # read-only sources
    kitti_root: Path = field(default_factory=lambda: Path(_env("RDQA_KITTI_ROOT", "~/data/av/kitti_raw")).expanduser())
    lerobot_root: Path = field(
        default_factory=lambda: Path(_env("RDQA_LEROBOT_ROOT", "~/data/vla/demos_v1")).expanduser()
    )
    data_dir: Path = field(default_factory=lambda: Path(_env("RDQA_DATA_DIR", str(REPO_ROOT / "data"))))
    results_dir: Path = field(default_factory=lambda: Path(_env("RDQA_RESULTS_DIR", str(REPO_ROOT / "results"))))
    mlflow_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", "http://localhost:15000"))
    device: str = field(default_factory=lambda: _env("RDQA_DEVICE", "cuda"))


def get_settings() -> Settings:
    return Settings()


def load_params(path: str | Path | None = None) -> dict:
    p = Path(path) if path else Path(_env("RDQA_PARAMS", str(REPO_ROOT / "params.yaml")))
    with open(p) as f:
        return yaml.safe_load(f)
