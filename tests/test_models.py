from lethe import MemoryItem, MemoryStore


def build():
    s = MemoryStore()
    s.add(MemoryItem("r1", "User said their sister is called Anaya.", "raw"))
    s.add(MemoryItem("s1", "User has a sister named Anaya.", "summary",
                     parents=("r1",), true_parents=("r1",)))
    # Lineage lost during consolidation: recorded parents empty, true parent is s1.
    s.add(MemoryItem("f1", "Family: one sibling, female, Anaya.", "fact",
                     parents=(), true_parents=("s1",)))
    s.add(MemoryItem("x1", "User likes chess.", "raw"))
    return s


def test_cascade_follows_recorded_lineage_only():
    s = build()
    removed = s.cascade_delete("r1")
    assert removed == {"r1", "s1"}
    assert "f1" in s.items  # survives: lineage was never recorded


def test_residue_finds_hidden_descendants_by_ground_truth():
    s = build()
    removed = s.cascade_delete("r1")
    assert s.residue(removed) == {"f1"}
    assert "x1" not in s.residue(removed)
