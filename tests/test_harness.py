import pytest

from lethe.harness import MemoryPipeline


def test_drop_rate_zero_preserves_full_lineage():
    pipe = MemoryPipeline(lineage_drop_rate=0.0, seed=1)
    r = pipe.add_raw("User lives in Pune.")
    created = pipe.consolidate([r.id])
    assert len(created) == 3  # summary, fact, cache

    removed = pipe.store.cascade_delete(r.id)
    assert removed == {r.id, *(c.id for c in created)}
    assert pipe.store.residue(removed) == set()
    assert pipe.stats().dropped_edge_rate == 0.0


def test_drop_rate_one_loses_all_recorded_edges():
    pipe = MemoryPipeline(lineage_drop_rate=1.0, seed=1)
    r = pipe.add_raw("User lives in Pune.")
    created = pipe.consolidate([r.id])

    removed = pipe.store.cascade_delete(r.id)
    assert removed == {r.id}
    assert pipe.store.residue(removed) == {c.id for c in created}
    assert pipe.stats().recorded_edge_count == 0
    assert pipe.stats().dropped_edge_rate == 1.0


def test_drop_rate_validation_and_unknown_parent():
    with pytest.raises(ValueError):
        MemoryPipeline(lineage_drop_rate=1.5)
    pipe = MemoryPipeline(lineage_drop_rate=0.5, seed=0)
    with pytest.raises(KeyError):
        pipe.add_derived("orphan", tier="summary", true_parents=("missing",))


def test_embed_all_returns_vectors_for_all_items():
    class DummyEmbedder:
        def embed(self, texts):
            return [[float(len(t))] for t in texts]

    pipe = MemoryPipeline(lineage_drop_rate=0.0, seed=0)
    r1 = pipe.add_raw("abc")
    r2 = pipe.add_raw("abcdef")
    vecs = pipe.embed_all(DummyEmbedder())
    assert vecs == {r1.id: [3.0], r2.id: [6.0]}


def test_seeded_edge_dropping_is_reproducible():
    def build(seed: int):
        pipe = MemoryPipeline(lineage_drop_rate=0.5, seed=seed)
        ids = []
        for i in range(10):
            r = pipe.add_raw(f"fact {i}")
            ids.append(r.id)
            pipe.consolidate([r.id])
        return {k: v.parents for k, v in pipe.store.items.items()}

    assert build(123) == build(123)
