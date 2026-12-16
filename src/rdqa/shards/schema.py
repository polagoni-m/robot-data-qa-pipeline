"""Sample schema versions and the conversions between them.

A sample is a dict ``{"__key__": str, "<field>.<ext>": bytes, ...}``; the extension names the codec
(``png`` image bytes, ``npy`` NumPy array, ``json`` UTF-8 JSON). ``meta.json`` carries
``schema_version``. The same field names are used in WebDataset tar members (``<key>.<field>.<ext>``)
and, without the extension, as Parquet column names.

Schema v1 (as first packaged)
    kitti:   image.png, lidar.npy (float32 N x 4: x y z reflectance, Velodyne frame; absent if the
             frame has no scan), calib.json, labels.json, meta.json
    lerobot: front.png, wrist.png (absent if that video frame does not decode), state.npy,
             action.npy, labels.json, meta.json

Schema v2 (changes)
    1. ``labels.json`` is renamed to ``annotations.json`` (Parquet column ``labels`` -> ``annotations``).
    2. ``meta.json`` gains ``qc_score``: a per-sample image-quality score in [0, 1] (half sharpness from
       the variance of the Laplacian, half exposure from the mean grey level) computed from the primary
       camera image. In Parquet it is also a top-level ``qc_score`` float column for filtering without
       decoding JSON.

Readers that only know v1 keep working through ``to_version(sample, 1)`` (the compatibility reader
``reader.iter_samples(..., as_version=1)``), and v1 data can be read as v2 with ``to_version(sample, 2)``.
"""

from __future__ import annotations

import json
import math

import numpy as np

CURRENT_SCHEMA = 2
SCHEMA_VERSIONS = (1, 2)
RENAMES = {1: {"labels.json": "annotations.json"}}  # applied when going from version k to k + 1
PRIMARY_IMAGE = ("image.png", "front.png")


def dumps(obj) -> bytes:
    """Canonical JSON (sorted keys, no spaces): the same object always gives the same bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def loads(b: bytes | str):
    return json.loads(b)


def sample_version(sample: dict) -> int:
    return int(loads(sample["meta.json"])["schema_version"])


def primary_image(sample: dict) -> bytes | None:
    for f in PRIMARY_IMAGE:
        if sample.get(f) is not None:
            return sample[f]
    return None


def qc_score(png: bytes | None) -> float:
    """Image-quality heuristic in [0, 1]; 0.0 when the image is missing or does not decode."""
    import cv2

    if not png:
        return 0.0
    g = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return 0.0
    lv = float(cv2.Laplacian(g, cv2.CV_64F).var())
    sharp = min(1.0, math.log10(lv + 1.0) / 3.0)  # Laplacian variance 1000 -> 1.0
    expo = max(0.0, 1.0 - abs(float(g.mean()) - 128.0) / 128.0)
    return round(0.5 * sharp + 0.5 * expo, 4)


def upgrade_1_to_2(sample: dict, compute_qc: bool = True) -> dict:
    out = {RENAMES[1].get(k, k): v for k, v in sample.items()}
    meta = loads(sample["meta.json"])
    meta["schema_version"] = 2
    meta["qc_score"] = qc_score(primary_image(sample)) if compute_qc else None
    out["meta.json"] = dumps(meta)
    return out


def downgrade_2_to_1(sample: dict) -> dict:
    back = {v: k for k, v in RENAMES[1].items()}
    out = {back.get(k, k): v for k, v in sample.items()}
    meta = loads(sample["meta.json"])
    meta["schema_version"] = 1
    meta.pop("qc_score", None)
    out["meta.json"] = dumps(meta)
    return out


def to_version(sample: dict, target: int, compute_qc: bool = False) -> dict:
    """Convert a sample of any known schema version to ``target`` (no-op if already there)."""
    if target not in SCHEMA_VERSIONS:
        raise ValueError(f"unknown schema version {target}")
    v = sample_version(sample)
    if v not in SCHEMA_VERSIONS:
        raise ValueError(f"sample {sample.get('__key__')} has unknown schema version {v}")
    while v < target:
        sample = upgrade_1_to_2(sample, compute_qc=compute_qc)
        v += 1
    while v > target:
        sample = downgrade_2_to_1(sample)
        v -= 1
    return sample


def field_names(dataset: str, version: int) -> list[str]:
    base = {"kitti": ["image.png", "lidar.npy", "calib.json", "labels.json", "meta.json"],
            "lerobot": ["front.png", "wrist.png", "state.npy", "action.npy", "labels.json", "meta.json"],
            "synthetic": ["image.png", "lidar.npy", "labels.json", "meta.json"]}[dataset]
    for v in range(1, version):
        base = [RENAMES[v].get(f, f) for f in base]
    return base


def column_of(field: str) -> str:
    return field.split(".", 1)[0]


def codec_of(field: str) -> str:
    return field.rsplit(".", 1)[1]
