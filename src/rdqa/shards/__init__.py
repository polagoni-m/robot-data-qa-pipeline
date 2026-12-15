"""Sharded multimodal dataset packaging: WebDataset tar and Parquet shards, manifests, integrity
verification, schema migration and PyTorch readers.

Layout of one packaged dataset variant (``<root>/<dataset>/<version>/<format>/``)::

    manifest.json            # written last: per-shard SHA-256, sizes, sample counts, schema, lineage
    manifest.parquet         # the shard table of manifest.json, for tools that prefer columns
    <split>/<split>-00000.tar        (format "wds")
    <split>/<split>-00000.parquet    (format "parquet")
"""

FORMATS = ("wds", "parquet")
EXT = {"wds": ".tar", "parquet": ".parquet"}
