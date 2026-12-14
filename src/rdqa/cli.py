"""Single-stage CLI used by dvc.yaml: python -m rdqa.cli <stage> [--profile full|reduced] [--device cuda|cpu]."""

from __future__ import annotations

import argparse
import json
import os

from . import stages
from .utils import setup_logging


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ingest", "autolabel", "quality", "dataset", "train", "gate", "drift"])
    ap.add_argument("--profile", choices=["full", "reduced"], default="full")
    ap.add_argument("--device", default=os.environ.get("RDQA_DEVICE", "cuda"))
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    s, p = stages.settings_for(a.profile), stages.params_for(a.profile)
    fn = getattr(stages, a.stage)
    if a.stage == "ingest":
        out = fn(s, p, fresh=a.fresh)
    elif a.stage in ("dataset", "gate"):
        out = fn(s, p)
    else:
        out = fn(s, p, a.device)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
