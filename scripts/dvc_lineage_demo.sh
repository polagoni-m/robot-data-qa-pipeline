#!/usr/bin/env bash
# Records DVC lineage evidence in results/dvc/: status, DAG, remote round trip (delete cache + outputs,
# pull back from the MinIO remote, verify hashes) and a dry-run repro after a parameter change.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/dvc
mkdir -p "$OUT"
{
  echo "## dvc status"; dvc status
  echo; echo "## dvc dag"; dvc dag
  echo; echo "## dvc data status (tracked outputs)"; dvc data status 2>/dev/null | head -20
  echo; echo "## remote round trip: remove local cache + dataset outputs, then dvc pull from s3://rdqa-dvc (MinIO)"
  before=$(find data/datasets -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
  rm -rf .dvc/cache data/datasets
  dvc pull 2>&1 | tail -2
  after=$(find data/datasets -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
  echo "dataset tree hash before=$before after=$after match=$([ "$before" = "$after" ] && echo yes || echo no)"
  echo; echo "## what a parameter change would rebuild (dvc repro --dry after keep_score 0.35 -> 0.40)"
  cp params.yaml /tmp/rdqa-params.bak
  sed -i 's/^  keep_score: 0.35 /  keep_score: 0.40 /' params.yaml
  dvc repro --dry 2>&1 | grep -E "^Running stage|^Stage|didn't change" | head -20
  cp /tmp/rdqa-params.bak params.yaml
  echo; echo "## dvc status after restoring params"; dvc status
} > "$OUT/lineage_demo.txt" 2>&1
cat "$OUT/lineage_demo.txt"
