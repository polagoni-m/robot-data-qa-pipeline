#!/usr/bin/env bash
# Create a kind cluster, load the slim runtime image, run the reduced pipeline as a Job, save logs.
# Requires: kind, kubectl, the Compose stack running (docker compose up -d minio postgres mlflow prefect).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/kind_reduced
mkdir -p "$OUT"
[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a
render() {  # fill __NAME__ path placeholders from .env
  sed -e "s#__RDQA_VENV__#${RDQA_VENV}#g" -e "s#__RDQA_REPO__#${RDQA_REPO}#g" \
      -e "s#__HF_CACHE__#${HF_CACHE}#g" -e "s#__TORCH_CACHE__#${TORCH_CACHE}#g" \
      -e "s#__KITTI_ROOT__#${KITTI_ROOT}#g" -e "s#__LEROBOT_ROOT__#${LEROBOT_ROOT}#g" "$1"
}
render k8s/kind-config.yaml > /tmp/rdqa-kind-config.yaml
kind get clusters | grep -qx rdqa || kind create cluster --config /tmp/rdqa-kind-config.yaml
kind load docker-image rdqa-runtime:local --name rdqa
docker network connect rdqa-net rdqa-control-plane 2>/dev/null || true
ip() { docker inspect -f '{{(index .NetworkSettings.Networks "rdqa-net").IPAddress}}' "$1"; }
sed -e "s/RDQA_MINIO_HOST/$(ip rdqa-minio)/g" -e "s/RDQA_MLFLOW_HOST/$(ip rdqa-mlflow)/g" \
    -e "s/RDQA_PREFECT_HOST/$(ip rdqa-prefect)/g" -e "s/RDQA_PG_HOST/$(ip rdqa-postgres)/g" \
    <(render k8s/pipeline-job.yaml) > /tmp/rdqa-job.yaml
kubectl --context kind-rdqa delete job rdqa-pipeline-reduced --ignore-not-found
t0=$(date +%s)
kubectl --context kind-rdqa apply -f /tmp/rdqa-job.yaml
kubectl --context kind-rdqa wait --for=condition=complete --timeout=60m job/rdqa-pipeline-reduced || true
t1=$(date +%s)
kubectl --context kind-rdqa logs job/rdqa-pipeline-reduced > "$OUT/job.log" 2>&1 || true
kubectl --context kind-rdqa get job rdqa-pipeline-reduced -o yaml > "$OUT/job_status.yaml"
echo "{\"wall_seconds\": $((t1 - t0))}" > "$OUT/job_wall_time.json"
