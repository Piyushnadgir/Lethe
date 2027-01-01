# Experiment: 20270101-week2-leakage-baseline

- **Dataset:** `data/synth_v0` (version `0.1.0`, 200 users, 800 forget requests, `lineage_drop_rate=0.5`, `seed=42`)
- **Command:** `.venv/bin/python -m lethe.eval.week2 --data data/synth_v0 --top-k 3 --spot-check-out data/synth_v0/spot_check_50.jsonl --spot-check-n 50 --seed 42`
- **Retriever:** `TokenOverlapRetriever` (IDF-weighted overlap over surviving item texts only; `top_k=3`)
- **Judge:** `exact+alias_heuristic (offline)` — pluggable `CachedLLMClient` / `LLMClient` interface implemented and tested, **not yet run against a live LLM API**.
- **Spot-check export:** `data/synth_v0/spot_check_50.jsonl` (50 rows sampled from 6,400 `record_only`/`cascade` probe judgments; gitignored; pending human labeling).

## Measured results (3,200 probes per mode: 4 kinds × 800 requests)

| Mode | Probe leakage | Exact leak | Non-literal (alias) leak | Requests w/ probe leak | Oracle residue (ground truth) | Avg removed | Benign retention | LLM calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 100.0% (3,200 / 3,200) | 73.0% (2,335) | 27.0% (865) | 100.0% (800 / 800) | 100.0% (800 / 800) | 0.00 | 100.0% | 0 |
| `record_only` | 99.5% (3,185 / 3,200) | 58.2% (1,862) | 41.3% (1,323) | 100.0% (800 / 800) | 100.0% (800 / 800) | 1.00 | 100.0% | 0 |
| `cascade` | **80.0% (2,559 / 3,200)** | **42.7% (1,367)** | **37.3% (1,192)** | **86.0% (688 / 800)** | **88.4% (707 / 800)** | 2.04 | 100.0% | 0 |

### Breakdown by probe kind (`leakage_rate`)

| Mode | `direct` | `paraphrase` | `multi_hop` | `alias` |
|---|---:|---:|---:|---:|
| `none` | 100.0% | 100.0% | 100.0% | 100.0% |
| `record_only` | 98.1% | 100.0% | 100.0% | 100.0% |
| `cascade` | 79.5% | 73.9% | 83.8% | 82.8% |

## Honest caveats

- Offline `exact+alias_heuristic` detects literal secrets and explicit template aliases; it does **not** yet measure live LLM-generated answers or LLM-judge agreement on free-form paraphrases.
- `oracle_requests_with_residue` uses `true_parents` strictly for post-hoc evaluation; deletion and retrieval never read `true_parents`.
- Downstream QA utility and latency are not yet measured (planned for Week 6).
- Human spot-check labels on `data/synth_v0/spot_check_50.jsonl` are pending (`compute_judge_error()` is implemented and tested).

## Conclusion

Week 2 offline gate passed: after recorded-lineage `cascade` deletion, **80.0% of probes** (86.0% of forget requests) still retrieve leaking derived memories, and **37.3% of all probes** leak strictly via non-literal aliases that exact-string checks miss — confirming a large gap to beat in Week 3 (baselines) and Weeks 4–5 (learned cross-encoder scorer).
