"""Synthetic multi-tier memory generator with ground-truth lineage."""

from __future__ import annotations

from .generator import (
    DATASET_VERSION,
    CascadeBaselineReport,
    FactRecord,
    ForgetTarget,
    ItemRecord,
    SyntheticDatasetConfig,
    SyntheticUser,
    evaluate_cascade_baseline,
    generate_dataset,
    generate_user,
    load_dataset,
    save_dataset,
)

__all__ = [
    "DATASET_VERSION",
    "CascadeBaselineReport",
    "FactRecord",
    "ForgetTarget",
    "ItemRecord",
    "SyntheticDatasetConfig",
    "SyntheticUser",
    "evaluate_cascade_baseline",
    "generate_dataset",
    "generate_user",
    "load_dataset",
    "save_dataset",
]
