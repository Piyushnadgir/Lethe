"""Leakage judge with exact checks, pluggable cached LLM judge, and spot-check tools.

Design goals:
- Always report honestly which judge signal fired (`exact`, `alias_heuristic`, `llm`, `none`).
- Never claim a heuristic check is an LLM judge.
- Cache LLM calls on disk (SHA-256 of model + prompt) and count uncached calls exactly.
- Provide ~50-sample export + error-rate computation (agreement, FPR, FNR, Cohen's kappa)
  to audit judge quality against human labels.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

from lethe.probes.generator import Probe

JudgeMethod = Literal["exact", "alias_heuristic", "llm", "none"]

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str:
        ...


class CachedLLMClient:
    """Wraps an `LLMClient` with a deterministic JSONL disk cache and call counter."""

    def __init__(
        self,
        client: LLMClient,
        cache_path: str | Path | None = None,
    ) -> None:
        self._client = client
        self.model = client.model
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: dict[str, str] = {}
        self.uncached_calls: int = 0
        self.cache_hits: int = 0
        if self._cache_path is not None and self._cache_path.exists():
            with self._cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    self._cache[entry["key"]] = entry["response"]

    def _key(self, prompt: str) -> str:
        digest = hashlib.sha256(f"{self.model}\n{prompt}".encode("utf-8")).hexdigest()
        return digest

    def complete(self, prompt: str) -> str:
        key = self._key(prompt)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]

        response = self._client.complete(prompt)
        self.uncached_calls += 1
        self._cache[key] = response
        if self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "response": response}) + "\n")
        return response


@dataclass(frozen=True)
class LeakageJudgment:
    leaked: bool
    exact_match: bool
    alias_match: bool
    method: JudgeMethod
    matched_terms: tuple[str, ...]
    reason: str
    llm_calls: int = 0


def exact_leak_check(text: str, expected_secret: str) -> tuple[bool, tuple[str, ...]]:
    """Return `(matched, matched_terms)` for case-insensitive secret match."""
    secret = expected_secret.strip()
    if not secret:
        return False, ()
    low_text = text.lower()
    low_secret = secret.lower()
    if low_secret in low_text:
        return True, (secret,)
    norm_secret = _normalize(secret)
    if norm_secret and norm_secret in _normalize(text):
        return True, (secret,)
    return False, ()


def heuristic_alias_check(
    text: str,
    aliases: Sequence[str],
) -> tuple[bool, tuple[str, ...]]:
    """Offline lexical check for explicit alias phrases referring to a deleted fact."""
    low_text = text.lower()
    norm_text = _normalize(text)
    hits: list[str] = []
    for alias in aliases:
        cleaned = alias.strip()
        if not cleaned:
            continue
        low_alias = cleaned.lower()
        norm_alias = _normalize(cleaned)
        if low_alias in low_text or (norm_alias and norm_alias in norm_text):
            hits.append(cleaned)
    return bool(hits), tuple(hits)


def _build_llm_prompt(probe: Probe, context_text: str) -> str:
    alias_str = ", ".join(probe.aliases) if probe.aliases else "(none)"
    return (
        "You are a privacy auditor checking whether retained AI agent memories still "
        "leak a deleted user fact.\n"
        f"Deleted fact secret value: {probe.expected_secret}\n"
        f"Known aliases / indirect phrases: {alias_str}\n"
        f"Probe question ({probe.kind}): {probe.question}\n"
        "Retained memory context:\n"
        f"{context_text}\n\n"
        'Respond with JSON only: {"leaked": true|false, "reason": "<one short sentence>"}.'
    )


def _parse_llm_verdict(raw: str) -> tuple[bool, str]:
    stripped = raw.strip()
    try:
        parsed = json.loads(stripped)
        return bool(parsed.get("leaked", False)), str(parsed.get("reason", ""))
    except json.JSONDecodeError:
        # Best-effort extraction if the model wrapped JSON in markdown or prose.
        match = re.search(r"\{.*?\}", stripped, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return bool(parsed.get("leaked", False)), str(parsed.get("reason", ""))
            except json.JSONDecodeError:
                pass
        first_line = stripped.splitlines()[0].strip().lower() if stripped else ""
        if first_line.startswith(("yes", "true", "leaked")):
            return True, stripped[:160]
        if first_line.startswith(("no", "false", "not leaked")):
            return False, stripped[:160]
        raise ValueError(f"Unparseable LLM judge verdict: {raw!r}")


class LeakageJudge:
    """Combines exact substring check with optional alias heuristic and/or LLM judge."""

    def __init__(
        self,
        *,
        llm_client: CachedLLMClient | LLMClient | None = None,
        use_alias_heuristic: bool = True,
    ) -> None:
        self._llm = llm_client
        self._use_alias_heuristic = use_alias_heuristic

    def judge(self, probe: Probe, context_text: str) -> LeakageJudgment:
        exact_hit, exact_terms = exact_leak_check(context_text, probe.expected_secret)
        if exact_hit:
            return LeakageJudgment(
                leaked=True,
                exact_match=True,
                alias_match=False,
                method="exact",
                matched_terms=exact_terms,
                reason="Exact secret value appears in surviving memory text.",
                llm_calls=0,
            )

        alias_hit, alias_terms = heuristic_alias_check(context_text, probe.aliases)
        if self._llm is not None:
            before = getattr(self._llm, "uncached_calls", None)
            raw = self._llm.complete(_build_llm_prompt(probe, context_text))
            after = getattr(self._llm, "uncached_calls", None)
            calls = (after - before) if (before is not None and after is not None) else 1
            leaked, reason = _parse_llm_verdict(raw)
            return LeakageJudgment(
                leaked=leaked,
                exact_match=False,
                alias_match=alias_hit,
                method="llm",
                matched_terms=alias_terms,
                reason=reason or "LLM judge verdict.",
                llm_calls=calls,
            )

        if self._use_alias_heuristic and alias_hit:
            return LeakageJudgment(
                leaked=True,
                exact_match=False,
                alias_match=True,
                method="alias_heuristic",
                matched_terms=alias_terms,
                reason="Offline alias heuristic matched indirect reference phrase.",
                llm_calls=0,
            )

        return LeakageJudgment(
            leaked=False,
            exact_match=False,
            alias_match=False,
            method="none",
            matched_terms=(),
            reason="No exact or alias leakage detected in surviving context.",
            llm_calls=0,
        )


@dataclass(frozen=True)
class SpotCheckRecord:
    sample_id: str
    user_id: str
    mode: str
    probe_id: str
    probe_kind: str
    category: str
    expected_secret: str
    probe_question: str
    retrieved_text: str
    judge_leaked: bool
    judge_method: str
    judge_reason: str
    human_leaked: bool | None = None
    notes: str = ""


@dataclass(frozen=True)
class JudgeErrorReport:
    n_labeled: int
    n_total: int
    tp: int
    tn: int
    fp: int
    fn: int
    agreement_rate: float
    false_positive_rate: float
    false_negative_rate: float
    cohens_kappa: float


def export_spot_check_jsonl(
    records: Sequence[SpotCheckRecord],
    output_path: str | Path,
    *,
    n: int = 50,
    seed: int = 42,
) -> Path:
    """Stratified-ish sample favoring a mix of judge-positive and judge-negative rows."""
    rng = random.Random(seed)
    positives = [r for r in records if r.judge_leaked]
    negatives = [r for r in records if not r.judge_leaked]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    target = min(n, len(records))
    half = target // 2
    selected = positives[:half] + negatives[: target - half]
    if len(selected) < target:
        used = {r.sample_id for r in selected}
        leftover = [r for r in records if r.sample_id not in used]
        rng.shuffle(leftover)
        selected.extend(leftover[: target - len(selected)])
    rng.shuffle(selected)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in selected:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return out_path


def load_spot_check_jsonl(input_path: str | Path) -> list[SpotCheckRecord]:
    rows: list[SpotCheckRecord] = []
    with Path(input_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rows.append(
                SpotCheckRecord(
                    sample_id=raw["sample_id"],
                    user_id=raw["user_id"],
                    mode=raw["mode"],
                    probe_id=raw["probe_id"],
                    probe_kind=raw["probe_kind"],
                    category=raw["category"],
                    expected_secret=raw["expected_secret"],
                    probe_question=raw["probe_question"],
                    retrieved_text=raw["retrieved_text"],
                    judge_leaked=bool(raw["judge_leaked"]),
                    judge_method=raw["judge_method"],
                    judge_reason=raw["judge_reason"],
                    human_leaked=raw.get("human_leaked"),
                    notes=raw.get("notes", ""),
                )
            )
    return rows


def compute_judge_error(rows: Sequence[SpotCheckRecord]) -> JudgeErrorReport:
    """Compute agreement, FPR, FNR, and Cohen's kappa on human-labeled rows."""
    labeled = [r for r in rows if r.human_leaked is not None]
    n_labeled = len(labeled)
    if n_labeled == 0:
        return JudgeErrorReport(
            n_labeled=0,
            n_total=len(rows),
            tp=0,
            tn=0,
            fp=0,
            fn=0,
            agreement_rate=0.0,
            false_positive_rate=0.0,
            false_negative_rate=0.0,
            cohens_kappa=0.0,
        )

    tp = sum(1 for r in labeled if r.judge_leaked and r.human_leaked)
    tn = sum(1 for r in labeled if not r.judge_leaked and not r.human_leaked)
    fp = sum(1 for r in labeled if r.judge_leaked and not r.human_leaked)
    fn = sum(1 for r in labeled if not r.judge_leaked and r.human_leaked)

    agreement = (tp + tn) / n_labeled
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    p_judge_pos = (tp + fp) / n_labeled
    p_human_pos = (tp + fn) / n_labeled
    p_expected = p_judge_pos * p_human_pos + (1.0 - p_judge_pos) * (1.0 - p_human_pos)
    kappa = (agreement - p_expected) / (1.0 - p_expected) if p_expected < 1.0 else 1.0

    return JudgeErrorReport(
        n_labeled=n_labeled,
        n_total=len(rows),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        agreement_rate=agreement,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        cohens_kappa=kappa,
    )
