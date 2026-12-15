"""Gate the VFM candidates against P12's baselines (ONNX export + parity + MLflow registry).

python scripts/vfm_gate.py --det dinov2-probe-auto dinov2-lora-auto
"""

from __future__ import annotations

import argparse

from rdqa.config import get_settings, load_params
from rdqa.utils import setup_logging
from rdqa.vfm import gate_vfm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", nargs="*", default=["dinov2-probe-auto", "dinov2-lora-auto"])
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup_logging()
    gate_vfm.run(get_settings(), load_params(), args.det, sam=not args.no_sam, device=args.device)


if __name__ == "__main__":
    main()
