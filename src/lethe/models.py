"""Core data model.

`parents` is the RECORDED lineage (what a real memory system tracked, possibly incomplete).
`true_parents` is GROUND TRUTH, available only in synthetic data. It is used for evaluation
and training labels, never at inference time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Tier = Literal["raw", "summary", "fact", "cache"]


@dataclass
class MemoryItem:
    id: str
    text: str
    tier: Tier = "raw"
    parents: tuple[str, ...] = ()
    true_parents: tuple[str, ...] = ()


class MemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, MemoryItem] = {}

    def add(self, item: MemoryItem) -> None:
        if item.id in self.items:
            raise ValueError(f"duplicate id {item.id!r}")
        self.items[item.id] = item

    def recorded_descendants(self, item_id: str) -> set[str]:
        """Items reachable through RECORDED lineage only (what naive cascade deletion sees)."""
        found: set[str] = set()
        frontier = {item_id}
        while frontier:
            nxt = {i.id for i in self.items.values()
                   if set(i.parents) & frontier and i.id not in found}
            found |= nxt
            frontier = nxt
        return found

    def cascade_delete(self, item_id: str) -> set[str]:
        """Delete the item and everything reachable through recorded lineage."""
        removed = {item_id} | self.recorded_descendants(item_id)
        for r in removed:
            self.items.pop(r, None)
        return removed

    def residue(self, deleted_ids: set[str]) -> set[str]:
        """Surviving items that still descend from deleted ids by GROUND-TRUTH lineage.
        This is the 'forgetting residue' Lethe is built to find and remove."""
        gone = set(deleted_ids)
        leaked: set[str] = set()
        changed = True
        while changed:
            changed = False
            for i in self.items.values():
                if i.id not in leaked and set(i.true_parents) & (gone | leaked):
                    leaked.add(i.id)
                    changed = True
        return leaked
