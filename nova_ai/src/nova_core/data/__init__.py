"""Dataset ingestion, preprocessing, deduplication, sharding, and starter corpora."""

from nova_core.data.pipeline import DatasetSplit, TextDatasetPipeline, sha256_hash
from nova_core.data.starter_corpus import STARTER_DATASETS, get_dataset_texts

__all__ = [
    "DatasetSplit",
    "STARTER_DATASETS",
    "TextDatasetPipeline",
    "get_dataset_texts",
    "sha256_hash",
]
