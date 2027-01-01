# Work plan (about 10 weeks at 8-10 hours/week)

**Gate status:**
- Week 0 (preliminary metadata triage, 2026-12-21): **PROVISIONAL GO** — all 8 papers verified on arXiv, BEMULA (`2610.18052`) & MemLeak (`2606.29788`) code/data located; no paper found training a learned post-hoc lineage-recovery scorer with cost vs LLM-judge comparison. Full PDF reading (incl. `LinEra`, `SBU`, `LMLineage`) still pending.
- Week 1 (harness & synthetic v0, 2026-12-21): **DONE** — 11 tests passing; dataset v0 generated locally (`data/synth_v0`); logged in `experiments/20261221-week1-synth-v0.md`.
- Week 2 (probes & leakage judge, 2027-01-01): **DONE (offline heuristic judge)** — 20 tests passing; 80.0% probe leakage remains after `cascade` (37.3% non-literal alias); logged in `experiments/20270101-week2-leakage-baseline.md`. Live LLM judge run + 50-sample human spot-check labels pending.

Rules: one experiment config per run, log every result in `experiments/`, commit small. Do not skip gates.

## Week 0 (3 days): literature check and go/no-go
- Read the papers in `LITERATURE.md`; fill the gap table.
- Check dataset and code availability for BEMULA, AfterDeleteBench, MemLeak.
- **Gate:** if a paper already trains a lineage-recovery model and reports cost vs LLM judge, pivot the angle (e.g. multi-hop, cost frontier, a specific memory framework) before writing code.
- Deliverable: 1-page gap memo.

## Week 1: memory harness and synthetic generator
- Build a controllable memory pipeline: raw conversation turns, LLM summaries, extracted facts, cache entries, embeddings.
- Generator makes users with facts, conversations, consolidation chains and paraphrases; ground-truth `true_parents` by construction; recorded `parents` randomly dropped to simulate lost lineage (configurable drop rate).
- Deliverable: dataset v0 (about 200 synthetic users), schema doc, tests.
- Done when: `MemoryStore.residue()` reports nonzero residue after naive cascade on v0.

## Week 2: probes and leakage measurement
- Probe suite per deleted fact: direct, paraphrased, multi-hop, aliased.
- Leakage judge: LLM judge plus exact checks; human spot-check on about 50 samples to estimate judge error.
- Reproduce the gap: no deletion vs record-only vs recorded-lineage cascade.
- **Gate:** a clear nonzero semantic leakage after cascade deletion. If leakage is already near zero, increase difficulty (heavier summarization, aliasing) or revisit the problem.
- Deliverable: baseline leakage table.

## Week 3: baselines
- B1 substring/fuzzy match. B2 embedding similarity threshold. B3 LLM judge over all memories. B4 BM25 + LLM judge on top-k.
- Report lineage P/R/F1, leakage, retention, LLM calls.
- Deliverable: baseline table; this is the number to beat.

## Weeks 4-5: trained lineage scorer
- Candidate generation: BM25 + embeddings, top-k across all tiers.
- Cross-encoder (small pretrained encoder fine-tuned on pairs): positives from `true_parents` closure; hard negatives from same-topic unrelated memories.
- Ablations: with/without hard negatives, model size, tier-aware features, k.
- Deliverable: scorer v1 with ablation table.
- Done when: beats B2 on F1 and approaches B3 at a fraction of the calls.

## Week 6: deletion planner and utility
- Actions: retire item, rebuild summary excluding the fact, redact span.
- Measure benign retention and QA utility before/after (own QA set per user).
- Deliverable: end-to-end `forget()` with leakage/retention/utility trade-off curve.

## Week 7: generalization
- Run on one external benchmark or an open-source memory framework (adapter). Train on synthetic, test external; document the shift.
- **Gate:** if performance collapses, add a small amount of external-style training data or adjust the generator, and report the gap honestly.

## Week 8: product surface
- MCP server exposing `forget`, `audit`, `explain` (which memories flagged and why).
- CLI and a small demo (before/after probe panel: "what does the agent still know?").
- Deliverable: demo GIF; Docker image.

## Week 9: write-up and release
- Short paper-style report (problem, method, benchmarks, ablations, limitations).
- Release dataset generator, eval harness, README polish.

## Week 10: buffer
- Fix gaps, extra ablations, resume bullets, blog post.

## Resume bullets to target (fill with real numbers)
- "Built Lethe, a lineage-recovery system for deletion in agent memory; cut semantic leakage from X% to Y% while retaining Z% of unrelated memories."
- "Trained a cross-encoder scorer matching LLM-judge F1 within N points at M times lower cost."
- "Released a synthetic benchmark generator with ground-truth lineage."

## Weekly checklist
- Results logged in `experiments/`
- Tests passing
- Gate status written at the top of this file
