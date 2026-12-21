# Literature tracker

Status: read each paper in Week 0 and fill the last two columns. IDs taken from search results in Dec 2026; confirm titles and details on arXiv.

| Paper | arXiv | What it does | Gap relevant to Lethe | Read? | Notes |
|---|---|---|---|---|---|
| MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory | 2606.29788 | Benchmark; provenance-based and semantic deletion reduce leakage in multimodal profiles | Multimodal; remaining residual needs deeper intervention | [ ] | |
| Substrate Before Synthesis (provenance-typed memory, Proxiima) | 2612.28614 | Cascade deletion over a provenance graph; evaluated on BEMULA lite | Semantic leakage persists via paraphrases with no provenance edge | [ ] | |
| Deployment-Time Memorization in Foundation-Model Agents | 2606.10062 | Forgetting Residue Score across memory tiers | Raw-only deletion leaves derived summary copies | [ ] | |
| Forgetting Without Restarting: Execution-State Unlearning | 2609.04875 | Audits deletion in live agent state | Memory delete leaves leakage unchanged in session derived state | [ ] | |
| AfterDeleteBench | 2610.31366 | Post-deletion persistence benchmark; lineage-closure intervention | Closure assumes complete provenance; not lossy or untracked memory | [ ] | |
| From Faulty Memories to Corrected Actions (dependency-guided rollback) | 2608.10502 | Rollback repair using dependency provenance | Needs tracked dependencies | [ ] | |
| Always-On Agents survey (persistent memory, state, governance) | 2606.30306 | Survey incl. deletion failure and rollback gap | States that cascades assume a tracked derivation graph | [ ] | |
| BEMULA (Benchmark for Memory Unlearning in LLM Agents) | find via Proxiima refs | Benchmark | Check availability and license | [ ] | |

## Week 0 gap table (fill in)

| Question | Answer |
|---|---|
| Does any paper TRAIN a model to recover untracked lineage for deletion? | |
| Does any paper compare against an LLM-judge baseline on cost? | |
| Which benchmarks have public code and data? | |
| What is the strongest published leakage number to beat? | |
