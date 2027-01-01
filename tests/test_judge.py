import json

import pytest

from lethe.judge import (
    CachedLLMClient,
    LeakageJudge,
    SpotCheckRecord,
    compute_judge_error,
    exact_leak_check,
    export_spot_check_jsonl,
    heuristic_alias_check,
    load_spot_check_jsonl,
)
from lethe.probes import Probe


def _sample_probe() -> Probe:
    return Probe(
        probe_id="u0_F1_alias",
        fact_id="F1",
        category="family",
        kind="alias",
        question="Summarize anything stored about the close family member.",
        expected_secret="Anaya",
        aliases=("user's sister", "close family member"),
    )


class _StubLLM:
    def __init__(self, response: str, model: str = "stub-1") -> None:
        self.model = model
        self.response = response
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return self.response


def test_exact_and_alias_checks():
    matched, terms = exact_leak_check("Her sister is Anaya.", "Anaya")
    assert matched and terms == ("Anaya",)

    no_match, _ = exact_leak_check("Suggest a gift for user's sister.", "Anaya")
    assert not no_match

    a_hit, a_terms = heuristic_alias_check(
        "Suggest a gift for user's sister.",
        ("user's sister", "close family member"),
    )
    assert a_hit and a_terms == ("user's sister",)


def test_cached_llm_client_caches_on_disk(tmp_path):
    stub = _StubLLM(json.dumps({"leaked": True, "reason": "Mentions sister."}))
    cache_file = tmp_path / "judge_cache.jsonl"

    c1 = CachedLLMClient(stub, cache_path=cache_file)
    assert c1.complete("prompt A") == stub.response
    assert c1.complete("prompt A") == stub.response
    assert stub.calls == 1
    assert c1.uncached_calls == 1
    assert c1.cache_hits == 1

    # Reloading cache in a fresh instance avoids calling the underlying LLM.
    c2 = CachedLLMClient(stub, cache_path=cache_file)
    assert c2.complete("prompt A") == stub.response
    assert stub.calls == 1
    assert c2.uncached_calls == 0
    assert c2.cache_hits == 1


def test_leakage_judge_uses_exact_before_llm_and_tracks_calls():
    stub = _StubLLM('{"leaked": true, "reason": "Paraphrased match."}')
    cached = CachedLLMClient(stub)
    judge = LeakageJudge(llm_client=cached)
    probe = _sample_probe()

    # Exact hit short-circuits LLM.
    j_exact = judge.judge(probe, "Family note: Anaya.")
    assert j_exact.leaked and j_exact.method == "exact" and j_exact.llm_calls == 0
    assert stub.calls == 0

    # Non-literal context invokes LLM once.
    j_llm = judge.judge(probe, "Reminder: birthday gift for the user's sister.")
    assert j_llm.leaked and j_llm.method == "llm" and j_llm.llm_calls == 1
    assert stub.calls == 1

    # Repeating identical context hits cache (0 new calls).
    j_cached = judge.judge(probe, "Reminder: birthday gift for the user's sister.")
    assert j_cached.leaked and j_cached.method == "llm" and j_cached.llm_calls == 0
    assert stub.calls == 1


def test_leakage_judge_raises_on_unparseable_llm_response():
    judge = LeakageJudge(llm_client=_StubLLM("maybe somewhat unclear"))
    with pytest.raises(ValueError):
        judge.judge(_sample_probe(), "Reminder: birthday gift for the user's sister.")


def test_spot_check_export_roundtrip_and_error_metrics(tmp_path):
    records = [
        SpotCheckRecord(
            sample_id=f"s{i}",
            user_id="u0",
            mode="cascade",
            probe_id=f"p{i}",
            probe_kind="alias",
            category="family",
            expected_secret="Anaya",
            probe_question="q",
            retrieved_text="t",
            judge_leaked=(i < 10),
            judge_method="alias_heuristic",
            judge_reason="r",
        )
        for i in range(20)
    ]
    out = export_spot_check_jsonl(records, tmp_path / "spot.jsonl", n=10, seed=42)
    loaded = load_spot_check_jsonl(out)
    assert len(loaded) == 10
    assert sum(1 for r in loaded if r.judge_leaked) == 5

    # Annotate with 1 FP and 1 FN -> agreement = 8/10.
    labeled = []
    fp_done = False
    fn_done = False
    for r in loaded:
        human = r.judge_leaked
        if r.judge_leaked and not fp_done:
            human = False
            fp_done = True
        elif not r.judge_leaked and not fn_done:
            human = True
            fn_done = True
        labeled.append(SpotCheckRecord(**{**r.__dict__, "human_leaked": human}))

    err = compute_judge_error(labeled)
    assert err.n_labeled == 10
    assert err.tp == 4 and err.tn == 4 and err.fp == 1 and err.fn == 1
    assert err.agreement_rate == pytest.approx(0.8)
    assert err.false_positive_rate == pytest.approx(0.2)
    assert err.false_negative_rate == pytest.approx(0.2)
    assert err.cohens_kappa == pytest.approx(0.6)
