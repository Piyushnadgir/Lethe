# Lethe

**Recover lineage after the fact, so "forget this" actually forgets.**

When you tell an AI agent to forget a fact, today's systems delete the stored record and stop. The fact usually survives in summaries, extracted facts, embeddings and caches built from it, often as paraphrases with no recorded link back to the source. Lethe finds those hidden copies and removes them without damaging unrelated memories.

> Status: early development. Research project; not a compliance tool and not legal advice.

## The problem

1. Agent memory is built by lossy summarization and consolidation.
2. That process destroys the lineage (which memory came from which source).
3. Deletion that cascades along recorded lineage therefore misses derived and paraphrased copies.
4. Published work shows mechanical cleanup can reach 100% while semantic leakage under probing still persists (see `docs/LITERATURE.md`).

## The idea

- **Lineage recovery:** train a model that scores "is this memory derived from the deleted fact?" over candidate memories, using retrieval for candidates and a trained cross-encoder to re-rank.
- **Safe deletion:** retire, rebuild or redact flagged memories while preserving unrelated ones.
- **Measure what matters:** semantic leakage under probes, benign-memory retention, downstream utility, and cost per deletion.

## Architecture

```
forget(fact) ─▶ candidate retrieval (BM25 + embeddings over all memory tiers)
                    │
                    ▼
        lineage scorer (cross-encoder)  ◀── trained on synthetic lineage chains
                    │
                    ▼
        deletion planner: retire / rebuild-without-fact / redact span
                    │
                    ▼
        audit: probe suite (direct, paraphrase, multi-hop, alias) + leakage report
```

## Roadmap

- [x] Core data model with recorded vs ground-truth lineage; residue metric; tests
- [ ] Week 0: literature check and go/no-go (metadata verified, full PDF reads pending — `docs/LITERATURE.md`, `docs/WORKPLAN.md`)
- [x] Memory harness and synthetic lineage generator (`src/lethe/harness/`, `src/lethe/synth/`, `docs/SCHEMA.md`)
- [x] Probe suite and leakage measurement; reproduce the gap (`src/lethe/probes/`, `src/lethe/judge/`, `src/lethe/eval/`; live LLM judge + human spot-check pending)
- [ ] Baselines: substring, embedding threshold, LLM judge
- [ ] Trained cross-encoder lineage scorer
- [ ] Deletion planner and utility preservation
- [ ] External benchmark and framework adapter
- [ ] MCP server (`forget`) and CLI, demo
- [ ] Write-up and dataset release

## Metrics

| Metric | Why |
|---|---|
| Semantic leakage rate (probe-based) | Core outcome: does the agent still reveal the fact? |
| Lineage recovery precision / recall / F1 | Quality of the scorer vs synthetic ground truth |
| Benign-memory retention | Deletion must not wreck unrelated memories |
| Downstream QA utility | Memory must stay useful after deletion |
| LLM calls and latency per deletion | Must be cheaper than judging every memory with an LLM |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Repo layout

```
src/lethe/      models.py (MemoryItem, MemoryStore, residue metric)
tests/          unit tests
docs/           BRIEF.md, WORKPLAN.md, LITERATURE.md, IDE_PROMPT.md
experiments/    experiment configs and logs
data/           generated datasets (gitignored)
```

## License

MIT
