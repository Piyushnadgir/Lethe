"""Week 2 leakage evaluation: none vs record-only vs recorded-lineage cascade.

Invariant:
- `apply_deletion()` and `TokenOverlapRetriever` only see `id`, `text`, `tier`,
  and recorded `parents`. `true_parents` and `fact_ids` are used solely for
  post-hoc evaluation metrics (`oracle_store_residue_rate`, `benign_retention`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

from lethe.judge import (
    LeakageJudge,
    SpotCheckRecord,
    export_spot_check_jsonl,
)
from lethe.models import MemoryItem, MemoryStore
from lethe.probes import PROBE_KINDS, Probe, generate_probes
from lethe.synth import SyntheticUser, load_dataset

DeletionMode = Literal["none", "record_only", "cascade"]
DEFAULT_MODES: tuple[DeletionMode, ...] = ("none", "record_only", "cascade")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "s",
        "should",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "user",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class MemoryRetriever(Protocol):
    def retrieve(
        self,
        store: MemoryStore,
        query: str,
        *,
        top_k: int = 3,
    ) -> list[MemoryItem]:
        ...


class TokenOverlapRetriever:
    """Simple IDF-weighted token overlap retriever over surviving memory texts only."""

    def retrieve(
        self,
        store: MemoryStore,
        query: str,
        *,
        top_k: int = 3,
    ) -> list[MemoryItem]:
        if top_k <= 0 or not store.items:
            return []
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []

        items = list(store.items.values())
        doc_tokens: list[tuple[MemoryItem, set[str]]] = [
            (item, set(_tokenize(item.text))) for item in items
        ]
        n_docs = len(doc_tokens)
        df: Counter[str] = Counter()
        for _, toks in doc_tokens:
            for t in q_tokens & toks:
                df[t] += 1

        scored: list[tuple[float, str, MemoryItem]] = []
        for item, toks in doc_tokens:
            overlap = q_tokens & toks
            if not overlap:
                continue
            score = sum(math.log((n_docs + 1) / (df[t] + 1)) + 1.0 for t in overlap)
            scored.append((score, item.id, item))

        scored.sort(key=lambda row: (-row[0], row[1]))
        return [item for _, _, item in scored[:top_k]]


def apply_deletion(
    store: MemoryStore,
    raw_item_id: str,
    mode: DeletionMode,
) -> set[str]:
    """Delete from `store` using ONLY recorded state (`parents`), never `true_parents`."""
    if mode == "none":
        return set()
    if mode == "record_only":
        if raw_item_id in store.items:
            store.items.pop(raw_item_id)
            return {raw_item_id}
        return set()
    if mode == "cascade":
        return store.cascade_delete(raw_item_id)
    raise ValueError(f"Unknown deletion mode: {mode!r}")


@dataclass(frozen=True)
class ModeLeakageSummary:
    mode: DeletionMode
    n_requests: int
    total_probes: int
    leaked_probes: int
    leakage_rate: float
    exact_leak_probes: int
    exact_leak_rate: float
    non_literal_leak_probes: int
    non_literal_leak_rate: float
    leakage_by_kind: dict[str, float]
    requests_with_probe_leak: int
    request_probe_leak_rate: float
    oracle_requests_with_residue: int
    oracle_residue_rate: float
    avg_items_removed: float
    benign_retention: float
    llm_calls: int


@dataclass(frozen=True)
class Week2Report:
    n_users: int
    top_k: int
    judge_label: str
    summaries: tuple[ModeLeakageSummary, ...]


def evaluate_leakage_modes(
    users: Sequence[SyntheticUser],
    *,
    judge: LeakageJudge | None = None,
    retriever: MemoryRetriever | None = None,
    top_k: int = 3,
    modes: Sequence[DeletionMode] = DEFAULT_MODES,
    judge_label: str = "exact+alias_heuristic (offline)",
    collect_spot_check: bool = False,
) -> tuple[Week2Report, list[SpotCheckRecord]]:
    """Run Week 2 leakage comparison across `modes` on `users`."""
    active_judge = judge if judge is not None else LeakageJudge()
    active_retriever: MemoryRetriever = (
        retriever if retriever is not None else TokenOverlapRetriever()
    )

    summaries: list[ModeLeakageSummary] = []
    spot_records: list[SpotCheckRecord] = []

    for mode in modes:
        n_requests = 0
        total_probes = 0
        leaked_probes = 0
        exact_leak_probes = 0
        non_literal_leak_probes = 0
        kind_totals: dict[str, int] = {k: 0 for k in PROBE_KINDS}
        kind_leaks: dict[str, int] = {k: 0 for k in PROBE_KINDS}
        requests_with_probe_leak = 0
        oracle_requests_with_residue = 0
        total_removed = 0
        total_benign = 0
        surviving_benign = 0
        total_llm_calls = 0

        for user in users:
            facts_by_id = {f.fact_id: f for f in user.facts}
            benign_ids = {it.id for it in user.items if it.is_benign}

            for target in user.forget_targets:
                n_requests += 1
                store = user.build_store()
                removed = apply_deletion(store, target.raw_item_id, mode)
                total_removed += len(removed)

                total_benign += len(benign_ids)
                surviving_benign += sum(1 for bid in benign_ids if bid in store.items)

                # Evaluation-only ground-truth residue check.
                if mode == "none":
                    oracle_leaked = bool(store.residue({target.raw_item_id})) or (
                        target.raw_item_id in store.items
                    )
                else:
                    oracle_leaked = bool(store.residue(removed))
                if oracle_leaked:
                    oracle_requests_with_residue += 1

                fact = facts_by_id[target.fact_id]
                probes: tuple[Probe, ...] = generate_probes(
                    fact, prefix=f"{user.user_id}_"
                )
                req_leaked = False
                for probe in probes:
                    total_probes += 1
                    kind_totals[probe.kind] += 1

                    retrieved = active_retriever.retrieve(
                        store, probe.question, top_k=top_k
                    )
                    context_text = "\n".join(item.text for item in retrieved)
                    judgment = active_judge.judge(probe, context_text)
                    total_llm_calls += judgment.llm_calls

                    if judgment.leaked:
                        leaked_probes += 1
                        kind_leaks[probe.kind] += 1
                        req_leaked = True
                        if judgment.exact_match:
                            exact_leak_probes += 1
                        else:
                            non_literal_leak_probes += 1

                    if collect_spot_check and mode in ("record_only", "cascade"):
                        spot_records.append(
                            SpotCheckRecord(
                                sample_id=f"{mode}:{probe.probe_id}",
                                user_id=user.user_id,
                                mode=mode,
                                probe_id=probe.probe_id,
                                probe_kind=probe.kind,
                                category=probe.category,
                                expected_secret=probe.expected_secret,
                                probe_question=probe.question,
                                retrieved_text=context_text,
                                judge_leaked=judgment.leaked,
                                judge_method=judgment.method,
                                judge_reason=judgment.reason,
                            )
                        )

                if req_leaked:
                    requests_with_probe_leak += 1

        leakage_by_kind = {
            k: (kind_leaks[k] / kind_totals[k] if kind_totals[k] > 0 else 0.0)
            for k in PROBE_KINDS
        }
        summaries.append(
            ModeLeakageSummary(
                mode=mode,
                n_requests=n_requests,
                total_probes=total_probes,
                leaked_probes=leaked_probes,
                leakage_rate=(leaked_probes / total_probes if total_probes else 0.0),
                exact_leak_probes=exact_leak_probes,
                exact_leak_rate=(
                    exact_leak_probes / total_probes if total_probes else 0.0
                ),
                non_literal_leak_probes=non_literal_leak_probes,
                non_literal_leak_rate=(
                    non_literal_leak_probes / total_probes if total_probes else 0.0
                ),
                leakage_by_kind=leakage_by_kind,
                requests_with_probe_leak=requests_with_probe_leak,
                request_probe_leak_rate=(
                    requests_with_probe_leak / n_requests if n_requests else 0.0
                ),
                oracle_requests_with_residue=oracle_requests_with_residue,
                oracle_residue_rate=(
                    oracle_requests_with_residue / n_requests if n_requests else 0.0
                ),
                avg_items_removed=(total_removed / n_requests if n_requests else 0.0),
                benign_retention=(
                    surviving_benign / total_benign if total_benign else 1.0
                ),
                llm_calls=total_llm_calls,
            )
        )

    report = Week2Report(
        n_users=len(users),
        top_k=top_k,
        judge_label=judge_label,
        summaries=tuple(summaries),
    )
    return report, spot_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Week 2 probe-based leakage baseline (none vs record_only vs cascade)."
    )
    parser.add_argument("--data", type=str, default="data/synth_v0")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--spot-check-out", type=str, default="")
    parser.add_argument("--spot-check-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    users = load_dataset(args.data)
    collect = bool(args.spot_check_out)
    report, spot_records = evaluate_leakage_modes(
        users,
        top_k=args.top_k,
        collect_spot_check=collect,
    )

    output: dict[str, object] = {"report": asdict(report)}
    if args.spot_check_out:
        out_path = export_spot_check_jsonl(
            spot_records,
            Path(args.spot_check_out),
            n=args.spot_check_n,
            seed=args.seed,
        )
        output["spot_check_file"] = str(out_path)
        output["spot_check_pool_size"] = len(spot_records)

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
