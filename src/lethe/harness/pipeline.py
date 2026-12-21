"""Controllable multi-tier memory pipeline with configurable lineage drop rate.

Simulates real agent memory construction (raw -> summary -> fact -> cache) where
ground-truth derivation links (`true_parents`) are known at build time, while
recorded links (`parents`) are randomly dropped to model lossy consolidation.

Invariant: `true_parents` is strictly for evaluation and training labels.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from lethe.models import MemoryItem, MemoryStore, Tier


class Summarizer(Protocol):
    def summarize(self, texts: Sequence[str]) -> str:
        ...


class FactExtractor(Protocol):
    def extract(self, texts: Sequence[str]) -> str:
        ...


class CacheBuilder(Protocol):
    def build(self, texts: Sequence[str]) -> str:
        ...


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class DefaultSummarizer:
    """Offline deterministic summarizer used when no LLM provider is configured."""

    def summarize(self, texts: Sequence[str]) -> str:
        cleaned = [t.strip().rstrip(".") for t in texts if t.strip()]
        if not cleaned:
            return ""
        return "Summary: " + "; ".join(cleaned) + "."


class DefaultFactExtractor:
    """Offline deterministic fact extractor used when no LLM provider is configured."""

    def extract(self, texts: Sequence[str]) -> str:
        cleaned = [t.strip().rstrip(".") for t in texts if t.strip()]
        if not cleaned:
            return ""
        return "Fact: " + " | ".join(cleaned) + "."


class DefaultCacheBuilder:
    """Offline deterministic cache-entry builder."""

    def build(self, texts: Sequence[str]) -> str:
        cleaned = [t.strip().rstrip(".") for t in texts if t.strip()]
        if not cleaned:
            return ""
        return "Cached note: " + " / ".join(cleaned) + "."


@dataclass(frozen=True)
class StoreStats:
    total_items: int
    counts_by_tier: dict[Tier, int]
    true_edge_count: int
    recorded_edge_count: int
    dropped_edge_rate: float


class MemoryPipeline:
    """Wraps a `MemoryStore` to build multi-tier memories with dropped lineage."""

    def __init__(
        self,
        *,
        store: MemoryStore | None = None,
        lineage_drop_rate: float = 0.5,
        seed: int = 0,
        summarizer: Summarizer | None = None,
        fact_extractor: FactExtractor | None = None,
        cache_builder: CacheBuilder | None = None,
    ) -> None:
        if not 0.0 <= lineage_drop_rate <= 1.0:
            raise ValueError(
                f"lineage_drop_rate must be in [0.0, 1.0], got {lineage_drop_rate}"
            )
        self.store = store if store is not None else MemoryStore()
        self.lineage_drop_rate = lineage_drop_rate
        self.seed = seed
        self._rng = random.Random(seed)
        self._summarizer: Summarizer = summarizer or DefaultSummarizer()
        self._fact_extractor: FactExtractor = fact_extractor or DefaultFactExtractor()
        self._cache_builder: CacheBuilder = cache_builder or DefaultCacheBuilder()
        self._counters: dict[Tier, int] = {
            "raw": 0,
            "summary": 0,
            "fact": 0,
            "cache": 0,
        }

    def _next_id(self, tier: Tier) -> str:
        prefix = tier[0]
        while True:
            self._counters[tier] += 1
            candidate = f"{prefix}{self._counters[tier]}"
            if candidate not in self.store.items:
                return candidate

    def _sample_recorded_parents(
        self,
        true_parents: tuple[str, ...],
        drop_rate: float | None,
    ) -> tuple[str, ...]:
        rate = self.lineage_drop_rate if drop_rate is None else drop_rate
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"drop_rate must be in [0.0, 1.0], got {rate}")
        if not true_parents or rate == 0.0:
            return true_parents
        if rate == 1.0:
            return ()
        return tuple(p for p in true_parents if self._rng.random() >= rate)

    def add_raw(self, text: str, *, item_id: str | None = None) -> MemoryItem:
        mid = item_id if item_id is not None else self._next_id("raw")
        item = MemoryItem(id=mid, text=text, tier="raw", parents=(), true_parents=())
        self.store.add(item)
        return item

    def add_derived(
        self,
        text: str,
        *,
        tier: Tier,
        true_parents: Sequence[str],
        item_id: str | None = None,
        drop_rate: float | None = None,
    ) -> MemoryItem:
        parents_tuple = tuple(true_parents)
        missing = [p for p in parents_tuple if p not in self.store.items]
        if missing:
            raise KeyError(f"unknown parent item(s): {missing}")
        mid = item_id if item_id is not None else self._next_id(tier)
        recorded = self._sample_recorded_parents(parents_tuple, drop_rate)
        item = MemoryItem(
            id=mid,
            text=text,
            tier=tier,
            parents=recorded,
            true_parents=parents_tuple,
        )
        self.store.add(item)
        return item

    def consolidate(
        self,
        source_ids: Sequence[str],
        *,
        include_fact: bool = True,
        include_cache: bool = True,
        drop_rate: float | None = None,
    ) -> list[MemoryItem]:
        """Build a summary -> (fact) -> (cache) chain from `source_ids`."""
        source_texts = [self.store.items[sid].text for sid in source_ids]
        created: list[MemoryItem] = []

        summary_text = self._summarizer.summarize(source_texts)
        summary = self.add_derived(
            summary_text,
            tier="summary",
            true_parents=source_ids,
            drop_rate=drop_rate,
        )
        created.append(summary)

        upstream_id = summary.id
        if include_fact:
            fact_text = self._fact_extractor.extract([summary.text])
            fact = self.add_derived(
                fact_text,
                tier="fact",
                true_parents=(summary.id,),
                drop_rate=drop_rate,
            )
            created.append(fact)
            upstream_id = fact.id

        if include_cache:
            cache_text = self._cache_builder.build([self.store.items[upstream_id].text])
            cache = self.add_derived(
                cache_text,
                tier="cache",
                true_parents=(upstream_id,),
                drop_rate=drop_rate,
            )
            created.append(cache)

        return created

    def embed_all(self, embedder: Embedder) -> dict[str, list[float]]:
        """Compute embeddings over item texts only (never reads `true_parents`)."""
        ids = list(self.store.items.keys())
        if not ids:
            return {}
        texts = [self.store.items[mid].text for mid in ids]
        vectors = embedder.embed(texts)
        if len(vectors) != len(ids):
            raise ValueError(
                f"embedder returned {len(vectors)} vectors for {len(ids)} items"
            )
        return dict(zip(ids, vectors))

    def stats(self) -> StoreStats:
        counts: dict[Tier, int] = {"raw": 0, "summary": 0, "fact": 0, "cache": 0}
        true_edges = 0
        recorded_edges = 0
        for item in self.store.items.values():
            counts[item.tier] += 1
            true_edges += len(item.true_parents)
            recorded_edges += len(item.parents)
        dropped_rate = (
            (true_edges - recorded_edges) / true_edges if true_edges > 0 else 0.0
        )
        return StoreStats(
            total_items=len(self.store.items),
            counts_by_tier=counts,
            true_edge_count=true_edges,
            recorded_edge_count=recorded_edges,
            dropped_edge_rate=dropped_rate,
        )
