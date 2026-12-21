# Literature tracker

Status: arXiv metadata and code availability checked in Dec 2026 (preliminary Week 0 triage). **Full PDF reading is still pending** — do not cite specific paper numbers until the full paper is read and verified directly.

| Paper | arXiv | What it does | Gap relevant to Lethe | Read? | Notes |
|---|---|---|---|---|---|
| MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory | 2606.29788 | Kuan Wang & Chao Zhang (Georgia Tech, NeurIPS). IPG taxonomy + benchmark; semantic deletion reduces residual leakage in multimodal profiles | Multimodal / visual cues; remaining residual needs deeper intervention | [ ] metadata verified | Code: `github.com/kuan-wang/memleak-bench`; Data: `huggingface.co/datasets/memleak-bench/memleak-benchmark` |
| Substrate Before Synthesis (provenance-typed memory) | 2612.28614 | Heinrich von Helmolt (Dec 2026). FAP+G provenance-typed memory tracking links from raw substrate to derived items | Assumes tracked provenance links from write time; does not recover lost post-hoc lineage | [ ] metadata verified | Check references & BEMULA-lite eval when reading PDF |
| Deployment-Time Memorization in Foundation-Model Agents | 2606.10062 | Studies PR vs AER frontier across summarization, retrieval breadth k, deletion mode; introduces Forgetting Residue Score (FRS) | Raw-only deletion leaves derived summary copies; does not train a lineage-recovery scorer | [ ] metadata verified | Useful metric alignment (FRS) |
| Forgetting Without Restarting: Execution-State Unlearning | 2609.04875 | Chao Yao et al. Formalizes execution-state unlearning for stateful agents as deterministic transition system | Runtime state & KV caches; assumes trajectory/token attribution for selective replay | [ ] metadata verified | Note comparison to full restart |
| AfterDeleteBench: Auditing Post-Deletion Information Persistence | 2610.31366 | Ehsan Saleh et al. (Ohio State). Paired exposed-vs-control audit for post-deletion persistence & non-verbatim reconstruction | Provenance-aware closure assumes complete provenance, not untracked/lossy memory | [ ] metadata verified | Code/data planned on GitHub post-peer-review (not yet public) |
| From Faulty Memories to Corrected Actions (dependency-guided rollback) | 2608.10502 | Yiqi Wang et al. Typed memory-to-action graph + dependency-guided rollback repair | Needs runtime-tracked dependencies | [ ] metadata verified | Compare cost/LLM-call framing |
| Always-On Agents survey (persistent memory, state, governance) | 2606.30306 | Tianyu Ding et al. Six state axes + lifecycle survey (435 works) + AOEP-v0 protocol | Field focuses on write/retrieve; forgetting/governance/recovery under-explored | [ ] metadata verified | Survey framing |
| BEMULA: Can Agents Forget When Asked? | 2610.18052 | Bofan Xie et al. (Tsinghua). 50 multi-session dialogues, 135 forget requests, 1,742 questions across 5 test suites | Strong external benchmark target for Week 7 generalization | [ ] metadata verified | Code & data: `github.com/Nboxff/bemula-benchmark` |

## Additional adjacent papers spotted during Week 0 triage (verify in full read)

| Paper | Topic | Why check |
|---|---|---|
| LinEra (cryptographic lineage-complete erasure) | Hierarchical key derivation along a lineage graph | Verify it assumes forward-tracked provenance at write time, not post-hoc recovery |
| Synchronized Backflow Unlearning (SBU) | Dependency-closure memory pruning + parameter alignment | Verify whether dependency closure assumes tracked edges vs learned recovery |
| LMLineage | Sentence/object-level content lineage | Verify scope (attribution/citations vs forgetting/deletion cost frontier) |

## Week 0 gap table (preliminary triage — confirm after reading full PDFs)

| Question | Answer |
|---|---|
| Does any paper TRAIN a model to recover untracked lineage for deletion? | None found in preliminary Dec 2026 search (verify LinEra, SBU, LMLineage, and 2612.28614 PDFs before locking claim). |
| Does any paper compare against an LLM-judge baseline on cost? | Rollback repair (2608.10502) compares LLM calls on tracked graphs; none found for learned post-hoc lineage recovery vs full LLM judge. |
| Which benchmarks have public code and data? | Public now: **BEMULA** (`github.com/Nboxff/bemula-benchmark`) and **MemLeak** (`github.com/kuan-wang/memleak-bench` + HF dataset). Pending release: **AfterDeleteBench** (post-review). |
| What is the strongest published leakage number to beat? | Pending full PDF reads (do not copy abstract numbers into claims until verified directly from paper tables). |
