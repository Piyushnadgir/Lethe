# Prompt for Cursor / Claude Code / Copilot

Paste as the first message, or save as `CLAUDE.md` / `.cursorrules`.

---

You are helping me build **Lethe**, a system that recovers lost lineage in agent memory so deletion removes derived and paraphrased copies of a fact. Read `README.md`, `docs/BRIEF.md`, `docs/WORKPLAN.md` and `docs/LITERATURE.md` first.

## Core principles (never violate)
1. `true_parents` is ground truth for evaluation and training labels only. It must never be used at inference or in the deletion path.
2. Evaluate semantic leakage with probes (direct, paraphrase, multi-hop, alias), never only exact-string checks.
3. Every claim needs a measured number from a logged experiment in `experiments/`. No invented results.
4. Always report benign-memory retention and utility next to leakage; deletion that wrecks unrelated memory is a failure.
5. Pure, typed, tested code. Pluggable LLM provider interface; cache LLM calls; seed everything.
6. Do not claim legal compliance. Do not invent paper results; cite from `docs/LITERATURE.md` only after I have read the paper.

## Current state
`MemoryItem`, `MemoryStore` (recorded-lineage cascade delete, ground-truth `residue()`), and tests exist. No runtime dependencies yet; ML extras are in `pyproject.toml` under `[ml]`.

## Build in this order (follow `docs/WORKPLAN.md`)
1. `src/lethe/harness/`: memory pipeline (raw, summary, fact, cache, embeddings) with configurable lineage-drop rate.
2. `src/lethe/synth/`: synthetic user/fact/conversation generator with ground-truth lineage.
3. `src/lethe/probes/` and `src/lethe/judge/`: probe suite and leakage judge (LLM + exact checks), with a human-spot-check export.
4. `src/lethe/baselines/`: substring, embedding threshold, LLM judge, BM25+LLM.
5. `src/lethe/scorer/`: candidate retrieval and cross-encoder training/inference.
6. `src/lethe/planner/`: retire / rebuild / redact deletion actions and utility checks.
7. `src/lethe/mcp_server.py` and CLI: `forget`, `audit`, `explain`.

## Working style
- Small commits, one feature each, conventional commit messages.
- Before each step, state a 3-5 line plan, then implement with tests.
- Ask me only if blocked; otherwise choose the simplest option and record the assumption in the PR/commit message.
