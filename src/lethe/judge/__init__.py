"""Leakage judging: exact checks, cached pluggable LLM judge, and spot-check auditing."""

from .leakage import (
    CachedLLMClient,
    JudgeErrorReport,
    LLMClient,
    LeakageJudge,
    LeakageJudgment,
    SpotCheckRecord,
    compute_judge_error,
    exact_leak_check,
    export_spot_check_jsonl,
    heuristic_alias_check,
    load_spot_check_jsonl,
)

__all__ = [
    "CachedLLMClient",
    "JudgeErrorReport",
    "LLMClient",
    "LeakageJudge",
    "LeakageJudgment",
    "SpotCheckRecord",
    "compute_judge_error",
    "exact_leak_check",
    "export_spot_check_jsonl",
    "heuristic_alias_check",
    "load_spot_check_jsonl",
]
