"""Fine-tune SlimSAM's mask decoder on the review-queue frames; zero-shot vs fine-tuned mask IoU.

python scripts/vfm_train_sam.py
"""

from __future__ import annotations

import argparse

from rdqa.config import get_settings, load_params
from rdqa.utils import setup_logging
from rdqa.vfm import sam_ft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup_logging()
    sam_ft.run(get_settings(), load_params(), args.device)


if __name__ == "__main__":
    main()
