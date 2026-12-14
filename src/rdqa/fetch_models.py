"""Download the pretrained weights used by the pipeline from the Hugging Face Hub (safetensors only)."""

from __future__ import annotations

from pathlib import Path

from .config import load_params


def yolo_weights(params: dict) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(params["train"]["weights_repo"], params["train"]["model"]))


def main() -> None:
    from huggingface_hub import snapshot_download

    p = load_params()
    pats = ["*.json", "*.safetensors", "*.txt"]
    for repo in (p["autolabel"]["detector"], p["autolabel"]["segmenter"]):
        print(repo, snapshot_download(repo, allow_patterns=pats))
    print("yolo", yolo_weights(p))


if __name__ == "__main__":
    main()
