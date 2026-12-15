#!/usr/bin/env bash
# CLI smoke test of the shard tools on synthetic data: pack, verify (exit 0), drop a shard (exit 4),
# migrate v1 -> v2 (verify exit 0). Fails on any unexpected exit code.
set -euo pipefail
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
python -m rdqa.shards pack synthetic --out "$W" --version v001 --target-mb 0.01 > /dev/null
V="$W/synthetic/v001/wds"
python -m rdqa.shards verify "$V"
python -m rdqa.shards migrate "$V" "$W/synthetic/v002/wds" --version v002
python -m rdqa.shards verify "$W/synthetic/v002/wds"
rm "$V/$(ls "$V/train" | head -1 | sed 's#^#train/#')"
set +e
python -m rdqa.shards verify "$V"
rc=$?
set -e
[ "$rc" -eq 4 ] || { echo "expected exit 4 (missing shard), got $rc"; exit 1; }
echo "shards smoke: OK"
