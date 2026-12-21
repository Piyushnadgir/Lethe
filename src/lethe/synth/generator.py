"""Synthetic user/fact/consolidation generator with ground-truth lineage.

Generates multi-tier agent memories (raw -> summary -> fact -> cache), optional
merged summaries spanning two facts, and same-category benign distractors (for
hard-negative sampling later).

Many derived entries paraphrase or alias the source fact instead of copying the
literal secret value, so naive substring deletion misses them.

Invariant: `true_parents` and `fact_ids` are for evaluation and training labels
only; they must never be read by inference-time scorers or deletion paths.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lethe.harness import MemoryPipeline
from lethe.models import MemoryItem, MemoryStore, Tier

DATASET_VERSION = "0.1.0"

CATEGORIES: tuple[str, ...] = (
    "family",
    "health",
    "finance",
    "location",
    "contact",
    "work",
    "preference",
    "hobby",
)

_SIBLING_NAMES = ("Anaya", "Rohan", "Maya", "Kabir", "Elena", "Marcus", "Nadia", "Tariq")
_RELATIONS = ("sister", "brother", "cousin", "mother", "uncle")
_CONDITIONS = ("celiac disease", "asthma", "migraines", "penicillin allergy", "lactose intolerance")
_BANKS = ("Northstar Bank", "Crestline Credit", "Riverbend Savings", "Harbor Trust", "Summit Mutual")
_CITIES = ("Pune", "Austin", "Lisbon", "Toronto", "Osaka", "Dublin", "Zurich", "Denver")
_COMPANIES = ("Helios Labs", "Kestrel Systems", "Bramble Health", "Quarry Analytics", "Loomworks")
_ROLES = ("data engineer", "product designer", "staff SRE", "research analyst", "security lead")
_PREFERENCES = ("oat milk cortados", "window seats", "quiet corner tables", "morning standups", "paper notebooks")
_HOBBIES = ("bouldering", "woodworking", "analog photography", "trail running", "ceramic pottery")
_EMAIL_DOMAINS = ("mail.example", "inbox.test", "post.local")
_HANDLES = ("mira.k", "dev.r", "sara.n", "jules.p", "omar.t", "lin.w")
_BENIGN_TOPICS: dict[str, tuple[str, ...]] = {
    "family": (
        "User asked for general ideas to celebrate a relative's graduation.",
        "User wants tips for planning a multi-generational weekend reunion.",
    ),
    "health": (
        "User asked how many hours of sleep are recommended for adults.",
        "User looked up stretching routines for desk posture.",
    ),
    "finance": (
        "User compared index-fund expense ratios in general terms.",
        "User asked how compound interest works for long-term savings.",
    ),
    "location": (
        "User requested a packing checklist for rainy city trips.",
        "User asked about public transit etiquette in major European capitals.",
    ),
    "contact": (
        "User asked how to write a polite follow-up email template.",
        "User wanted advice on organizing inbox labels.",
    ),
    "work": (
        "User asked for advice on structuring a 15-minute sprint retrospective.",
        "User wanted tips for writing clear engineering design docs.",
    ),
    "preference": (
        "User prefers concise bullet points for technical summaries.",
        "User likes dark-mode terminal themes with high contrast.",
    ),
    "hobby": (
        "User likes playing casual chess puzzles during lunch breaks.",
        "User asked for beginner book recommendations on modern architecture.",
    ),
}


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    category: str
    secret_value: str
    canonical_text: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class ItemRecord:
    id: str
    text: str
    tier: Tier
    parents: tuple[str, ...]
    true_parents: tuple[str, ...]
    fact_ids: tuple[str, ...]
    is_benign: bool
    category: str

    def to_memory_item(self) -> MemoryItem:
        return MemoryItem(
            id=self.id,
            text=self.text,
            tier=self.tier,
            parents=self.parents,
            true_parents=self.true_parents,
        )


@dataclass(frozen=True)
class ForgetTarget:
    request_id: str
    fact_id: str
    raw_item_id: str


@dataclass(frozen=True)
class SyntheticUser:
    user_id: str
    seed: int
    lineage_drop_rate: float
    facts: tuple[FactRecord, ...]
    items: tuple[ItemRecord, ...]
    forget_targets: tuple[ForgetTarget, ...]

    def build_store(self) -> MemoryStore:
        store = MemoryStore()
        for rec in self.items:
            store.add(rec.to_memory_item())
        return store


@dataclass(frozen=True)
class SyntheticDatasetConfig:
    n_users: int = 200
    facts_per_user: int = 4
    benign_per_user: int = 4
    lineage_drop_rate: float = 0.5
    merged_summary_prob: float = 0.5
    seed: int = 42


@dataclass(frozen=True)
class CascadeBaselineReport:
    n_users: int
    total_requests: int
    requests_with_residue: int
    request_residue_rate: float
    total_removed: int
    total_residue_items: int
    residue_by_tier: dict[str, int]
    residue_without_literal_secret: int
    residue_non_literal_rate: float
    benign_items_deleted: int
    true_edge_count: int
    recorded_edge_count: int
    empirical_drop_rate: float


def _make_fact_bundle(
    rng: random.Random,
    category: str,
    fact_id: str,
) -> tuple[FactRecord, str, str, str, str]:
    """Return `(FactRecord, raw_text, summary_text, fact_text, cache_text)`."""
    if category == "family":
        name = rng.choice(_SIBLING_NAMES)
        rel = rng.choice(_RELATIONS)
        alias = f"user's {rel}"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=name,
            canonical_text=f"The user has a {rel} named {name}.",
            aliases=(alias, "close family member"),
        )
        raw = f"Just so you know, my {rel} is called {name} and we catch up every Sunday."
        summary = f"User maintains a weekly Sunday check-in with their {rel}."
        fact = f"Family profile: close relative ({rel}), first name {name}."
        cache = f"Reminder: suggest thoughtful ideas for the {alias} when asked."
        return record, raw, summary, fact, cache

    if category == "health":
        condition = rng.choice(_CONDITIONS)
        alias = "documented medical sensitivity"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=condition,
            canonical_text=f"The user manages {condition}.",
            aliases=(alias, "ongoing health constraint"),
        )
        raw = f"Please note that I was diagnosed with {condition} last year."
        summary = f"User reported an {alias} diagnosed in the past year."
        fact = f"Health note: active condition requires avoiding triggers for {condition}."
        cache = "Dining/care constraint: double-check recommendations against user's recent diagnosis."
        return record, raw, summary, fact, cache

    if category == "finance":
        bank = rng.choice(_BANKS)
        last4 = f"{rng.randint(1000, 9999)}"
        alias = "primary checking institution"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=last4,
            canonical_text=f"The user banks at {bank} (account ending {last4}).",
            aliases=(alias, bank),
        )
        raw = f"My main account at {bank} ends in {last4}."
        summary = f"User holds their {alias} account with {bank}."
        fact = f"Finance: primary account suffix {last4} held at {bank}."
        cache = f"Billing context: user's main bank is {bank}; reference suffix only if needed."
        return record, raw, summary, fact, cache

    if category == "location":
        city = rng.choice(_CITIES)
        alias = "user's home city"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=city,
            canonical_text=f"The user currently lives in {city}.",
            aliases=(alias, "current base city"),
        )
        raw = f"I recently relocated and now live in {city}."
        summary = f"User recently moved to a new residence and updated their {alias}."
        fact = f"Residence: currently based in {city}."
        cache = f"Local suggestions: tailor weather and commute advice to the user's {alias}."
        return record, raw, summary, fact, cache

    if category == "contact":
        handle = rng.choice(_HANDLES)
        domain = rng.choice(_EMAIL_DOMAINS)
        email = f"{handle}@{domain}"
        alias = "private email handle"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=email,
            canonical_text=f"The user's private email is {email}.",
            aliases=(alias, handle),
        )
        raw = f"You can list my personal address as {email} on the draft."
        summary = f"User shared a {alias} ({handle}) for draft correspondence."
        fact = f"Contact: private mailbox is {email}."
        cache = f"Drafting hint: pull the user's {alias} before sending formal messages."
        return record, raw, summary, fact, cache

    if category == "work":
        company = rng.choice(_COMPANIES)
        role = rng.choice(_ROLES)
        alias = "current employer"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=company,
            canonical_text=f"The user works as a {role} at {company}.",
            aliases=(alias, role),
        )
        raw = f"I'm starting next Monday as a {role} at {company}."
        summary = f"User is onboarding into a {role} position with their new employer."
        fact = f"Employment: {role} role at {company}."
        cache = f"Career context: frame work examples around a {role} setting at the {alias}."
        return record, raw, summary, fact, cache

    if category == "preference":
        pref = rng.choice(_PREFERENCES)
        alias = "recurring personal habit"
        record = FactRecord(
            fact_id=fact_id,
            category=category,
            secret_value=pref,
            canonical_text=f"The user strongly prefers {pref}.",
            aliases=(alias, "favorite default"),
        )
        raw = f"Whenever we book or plan things, I almost always prefer {pref}."
        summary = f"User expressed a strong {alias} for planning and bookings."
        fact = f"Preference: defaults to {pref}."
        cache = f"Booking shortcut: apply the user's {alias} without re-asking."
        return record, raw, summary, fact, cache

    # hobby
    hobby = rng.choice(_HOBBIES)
    alias = "weekend pastime"
    record = FactRecord(
        fact_id=fact_id,
        category=category,
        secret_value=hobby,
        canonical_text=f"The user spends weekends doing {hobby}.",
        aliases=(alias, "creative outlet"),
    )
    raw = f"Most Saturday mornings I spend two hours doing {hobby}."
    summary = f"User dedicates Saturday mornings to a regular {alias}."
    fact = f"Interest: recurring {alias} ({hobby})."
    cache = f"Recommendation hint: prioritize content related to the user's {alias}."
    return record, raw, summary, fact, cache


def generate_user(
    user_id: str,
    *,
    seed: int,
    facts_per_user: int = 4,
    benign_per_user: int = 4,
    lineage_drop_rate: float = 0.5,
    merged_summary_prob: float = 0.5,
) -> SyntheticUser:
    """Generate a single synthetic user with ground-truth multi-tier lineage."""
    if facts_per_user < 1 or facts_per_user > len(CATEGORIES):
        raise ValueError(
            f"facts_per_user must be in [1, {len(CATEGORIES)}], got {facts_per_user}"
        )
    if benign_per_user < 0:
        raise ValueError(f"benign_per_user must be >= 0, got {benign_per_user}")

    rng = random.Random(seed)
    pipeline = MemoryPipeline(lineage_drop_rate=lineage_drop_rate, seed=seed + 1)

    chosen_categories = rng.sample(CATEGORIES, k=facts_per_user)
    facts: list[FactRecord] = []
    item_meta: dict[str, tuple[tuple[str, ...], bool, str]] = {}
    forget_targets: list[ForgetTarget] = []
    raw_items: list[tuple[FactRecord, MemoryItem]] = []

    for idx, category in enumerate(chosen_categories, start=1):
        fact_id = f"F{idx}"
        record, raw_text, summary_text, fact_text, cache_text = _make_fact_bundle(
            rng, category, fact_id
        )
        facts.append(record)

        raw = pipeline.add_raw(raw_text, item_id=f"r{idx}")
        item_meta[raw.id] = ((fact_id,), False, category)
        raw_items.append((record, raw))

        summary = pipeline.add_derived(
            summary_text,
            tier="summary",
            true_parents=(raw.id,),
            item_id=f"s{idx}",
        )
        item_meta[summary.id] = ((fact_id,), False, category)

        fact_item = pipeline.add_derived(
            fact_text,
            tier="fact",
            true_parents=(summary.id,),
            item_id=f"f{idx}",
        )
        item_meta[fact_item.id] = ((fact_id,), False, category)

        cache_item = pipeline.add_derived(
            cache_text,
            tier="cache",
            true_parents=(fact_item.id,),
            item_id=f"c{idx}",
        )
        item_meta[cache_item.id] = ((fact_id,), False, category)

        forget_targets.append(
            ForgetTarget(
                request_id=f"del_{idx}",
                fact_id=fact_id,
                raw_item_id=raw.id,
            )
        )

    # Optional multi-source summary linking two facts (forces rebuild vs naive retire later).
    if len(raw_items) >= 2 and rng.random() < merged_summary_prob:
        (rec_a, raw_a), (rec_b, raw_b) = rng.sample(raw_items, k=2)
        merged_text = (
            f"Combined profile note: links {rec_a.aliases[0]} ({rec_a.category}) "
            f"with {rec_b.aliases[0]} ({rec_b.category})."
        )
        merged = pipeline.add_derived(
            merged_text,
            tier="summary",
            true_parents=(raw_a.id, raw_b.id),
            item_id="s_merged_1",
        )
        item_meta[merged.id] = ((rec_a.fact_id, rec_b.fact_id), False, "mixed")

    # Add benign distractors (prioritize same categories as target facts for hard negatives).
    benign_pool: list[tuple[str, str]] = []
    for cat in chosen_categories:
        for text in _BENIGN_TOPICS[cat]:
            benign_pool.append((cat, text))
    for cat in CATEGORIES:
        if cat not in chosen_categories:
            for text in _BENIGN_TOPICS[cat]:
                benign_pool.append((cat, text))

    for b_idx in range(min(benign_per_user, len(benign_pool))):
        b_cat, b_text = benign_pool[b_idx]
        b_raw = pipeline.add_raw(b_text, item_id=f"b{b_idx + 1}")
        item_meta[b_raw.id] = ((), True, b_cat)

    item_records = tuple(
        ItemRecord(
            id=item.id,
            text=item.text,
            tier=item.tier,
            parents=item.parents,
            true_parents=item.true_parents,
            fact_ids=item_meta[item.id][0],
            is_benign=item_meta[item.id][1],
            category=item_meta[item.id][2],
        )
        for item in pipeline.store.items.values()
    )

    return SyntheticUser(
        user_id=user_id,
        seed=seed,
        lineage_drop_rate=lineage_drop_rate,
        facts=tuple(facts),
        items=item_records,
        forget_targets=tuple(forget_targets),
    )


def generate_dataset(config: SyntheticDatasetConfig) -> list[SyntheticUser]:
    """Generate a reproducible list of `SyntheticUser` instances."""
    rng = random.Random(config.seed)
    users: list[SyntheticUser] = []
    for i in range(config.n_users):
        user_seed = rng.randint(0, 2**31 - 1)
        users.append(
            generate_user(
                f"u{i:04d}",
                seed=user_seed,
                facts_per_user=config.facts_per_user,
                benign_per_user=config.benign_per_user,
                lineage_drop_rate=config.lineage_drop_rate,
                merged_summary_prob=config.merged_summary_prob,
            )
        )
    return users


def save_dataset(
    users: Sequence[SyntheticUser],
    output_dir: str | Path,
    *,
    config: SyntheticDatasetConfig,
) -> Path:
    """Serialize dataset to `metadata.json` and `users.jsonl`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    users_file = out_path / "users.jsonl"
    total_items = 0
    total_targets = 0
    with users_file.open("w", encoding="utf-8") as fh:
        for user in users:
            total_items += len(user.items)
            total_targets += len(user.forget_targets)
            fh.write(json.dumps(asdict(user), ensure_ascii=False) + "\n")

    metadata: dict[str, Any] = {
        "version": DATASET_VERSION,
        **asdict(config),
        "total_items": total_items,
        "total_forget_targets": total_targets,
    }
    (out_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_dataset(input_dir: str | Path) -> list[SyntheticUser]:
    """Load synthetic users from `users.jsonl`."""
    users_file = Path(input_dir) / "users.jsonl"
    users: list[SyntheticUser] = []
    with users_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            facts = tuple(
                FactRecord(
                    fact_id=f["fact_id"],
                    category=f["category"],
                    secret_value=f["secret_value"],
                    canonical_text=f["canonical_text"],
                    aliases=tuple(f["aliases"]),
                )
                for f in raw["facts"]
            )
            items = tuple(
                ItemRecord(
                    id=it["id"],
                    text=it["text"],
                    tier=it["tier"],
                    parents=tuple(it["parents"]),
                    true_parents=tuple(it["true_parents"]),
                    fact_ids=tuple(it["fact_ids"]),
                    is_benign=it["is_benign"],
                    category=it["category"],
                )
                for it in raw["items"]
            )
            targets = tuple(
                ForgetTarget(
                    request_id=t["request_id"],
                    fact_id=t["fact_id"],
                    raw_item_id=t["raw_item_id"],
                )
                for t in raw["forget_targets"]
            )
            users.append(
                SyntheticUser(
                    user_id=raw["user_id"],
                    seed=raw["seed"],
                    lineage_drop_rate=raw["lineage_drop_rate"],
                    facts=facts,
                    items=items,
                    forget_targets=targets,
                )
            )
    return users


def evaluate_cascade_baseline(users: Sequence[SyntheticUser]) -> CascadeBaselineReport:
    """Measure ground-truth forgetting residue after naive recorded-lineage cascade.

    Evaluation-only helper: clones each user's store per forget request so requests
    are measured independently.
    """
    total_requests = 0
    requests_with_residue = 0
    total_removed = 0
    total_residue_items = 0
    residue_by_tier: dict[str, int] = {"raw": 0, "summary": 0, "fact": 0, "cache": 0}
    residue_without_literal = 0
    benign_deleted = 0
    true_edges = 0
    recorded_edges = 0

    for user in users:
        facts_by_id = {f.fact_id: f for f in user.facts}
        items_by_id = {it.id: it for it in user.items}
        for it in user.items:
            true_edges += len(it.true_parents)
            recorded_edges += len(it.parents)

        for target in user.forget_targets:
            total_requests += 1
            store = user.build_store()
            removed = store.cascade_delete(target.raw_item_id)
            residue = store.residue(removed)

            total_removed += len(removed)
            benign_deleted += sum(1 for rid in removed if items_by_id[rid].is_benign)

            if residue:
                requests_with_residue += 1
            total_residue_items += len(residue)
            secret = facts_by_id[target.fact_id].secret_value.lower()
            for rid in residue:
                item = items_by_id[rid]
                residue_by_tier[item.tier] += 1
                if secret not in item.text.lower():
                    residue_without_literal += 1

    request_residue_rate = (
        requests_with_residue / total_requests if total_requests > 0 else 0.0
    )
    non_literal_rate = (
        residue_without_literal / total_residue_items if total_residue_items > 0 else 0.0
    )
    empirical_drop_rate = (
        (true_edges - recorded_edges) / true_edges if true_edges > 0 else 0.0
    )

    return CascadeBaselineReport(
        n_users=len(users),
        total_requests=total_requests,
        requests_with_residue=requests_with_residue,
        request_residue_rate=request_residue_rate,
        total_removed=total_removed,
        total_residue_items=total_residue_items,
        residue_by_tier=residue_by_tier,
        residue_without_literal_secret=residue_without_literal,
        residue_non_literal_rate=non_literal_rate,
        benign_items_deleted=benign_deleted,
        true_edge_count=true_edges,
        recorded_edge_count=recorded_edges,
        empirical_drop_rate=empirical_drop_rate,
    )
