#!/usr/bin/env bash
# Initialise DVC with the MinIO bucket as the remote (credentials go to .dvc/config.local, not git).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .dvc ] || dvc init -q
dvc config core.autostage false
dvc remote add -f -d minio s3://rdqa-dvc
dvc remote modify minio endpointurl "${RDQA_S3_ENDPOINT:-http://localhost:19000}"
dvc remote modify --local minio access_key_id "${MINIO_ROOT_USER:-rdqaadmin}"
dvc remote modify --local minio secret_access_key "${MINIO_ROOT_PASSWORD:-rdqa-secret-key}"
python - <<'PY'
from rdqa.config import get_settings
from rdqa.storage import get_store
get_store(get_settings(), bucket="rdqa-dvc")  # creates the bucket if missing
PY
