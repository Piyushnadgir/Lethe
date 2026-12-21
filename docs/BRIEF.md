# Lethe: Project Brief

## One-liner
A system that recovers lost lineage in agent memory so a deletion request removes the original record and every derived or paraphrased copy, without harming unrelated memories.

## Plain-language explanation
You tell an AI assistant "forget my sister's name". It deletes the note where you said it. But two weeks earlier the assistant wrote a summary ("user has a sister named Anaya") and extracted a fact ("family: one sibling, Anaya"). Those survive, because nothing recorded that they came from the deleted note. Ask the right question later and the assistant still knows. Lethe is a model plus deletion pipeline that finds those hidden descendants and removes them.

## Problem statement
Agent memories are built by lossy summarization, so the link from a derived memory back to its source is gone and deletion cannot cascade. Can lineage be recovered after the fact, finding every memory that still carries a deleted fact (paraphrases included), and removed without damaging unrelated memories?

## Why this is a real, open gap (as of Dec 2026)
Recent papers report that deleting the stored record leaves leakage in derived state; that provenance cascade can reach 100% on mapped items yet leave substantial semantic leakage through unlinked paraphrases; and a survey notes cascades assume a tracked derivation graph that lossy summarization has already destroyed. See `LITERATURE.md`.

## Honest novelty statement
Agent forgetting as a topic is NOT new and is active. The claim is narrower: learned recovery of untracked lineage, evaluated on leakage, retention, utility and cost against LLM-judge baselines. Verify in Week 0 that no existing paper already does exactly this before committing.

## Contributions to aim for
1. A reproducible measurement of semantic leakage after naive and provenance-based deletion.
2. A synthetic generator with ground-truth lineage through summarization, extraction and paraphrase chains.
3. A trained lineage scorer that beats embedding-threshold and matches or approaches an LLM judge at a fraction of the cost.
4. A deletion planner that preserves unrelated memories and downstream utility.
5. A memory-store-agnostic library plus MCP `forget` tool.

## Scope v1
Text memory only. Tiers: raw, summary, extracted fact, cache. Single user. Synthetic data first, then one external benchmark or open-source memory framework for generalization.

## Out of scope (v1)
Multimodal memory, model-weight unlearning, multi-user identity resolution, legal compliance claims.

## Success criteria
- Clear, measured reduction in semantic leakage versus naive and provenance-only deletion.
- Benign-memory retention stays high (target set after the Week 2 baseline).
- Lineage scorer cost per deletion far below judging every memory with an LLM.
- Generalizes from synthetic training data to an external benchmark with a documented drop.

## Risks
- Prior art may already cover the gap: mitigated by the Week 0 gate.
- Leakage may not reach zero: report the measured reduction honestly.
- Synthetic-to-real shift: test on an external benchmark early (Week 7), not last.
- LLM-judge noise: use human spot-check on a sample.
