#!/usr/bin/env bash
# Bring up the stack and run the reduced (CPU) pipeline as the one-shot `pipeline` service.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] || cp .env.example .env
docker compose up -d minio postgres mlflow prefect review
mkdir -p results/compose_reduced
t0=$(date +%s)
docker compose --profile run run --rm pipeline 2>&1 | tee results/compose_reduced/pipeline_container.log
echo "{\"wall_seconds\": $(( $(date +%s) - t0 ))}" > results/compose_reduced/container_wall_time.json
