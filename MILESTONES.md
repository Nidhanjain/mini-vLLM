# Milestones

Assumes 3-4 hours/day, plus 1 DSA problem a day so that gate does not decay. Roughly 2.5 weeks.

| Milestone | Days | Deliverable | Exit test |
|---|---|---|---|
| **M0** Baselines | 1 | HF greedy `generate` script, timing helper, workload generator (done) | `python benchmarks/baseline_hf.py` prints tokens/sec for batch sizes 1, 8, 16 |
| **M1** Own GPT-2 | 2-4 | `model/gpt2.py` and `model/weights.py`, simple contiguous KV (a list of tensors per layer) | Unskip `test_equivalence_hf.py` (contiguous mode): greedy tokens equal HF on 20 prompts in fp32 on CPU |
| **M2** Block allocator | 5-6 | `BlockAllocator`, `KVCachePool`, slot mapping | `test_block_allocator.py` passes, including a random allocate/free fuzz test |
| **M3** Paged attention | 7-8 | `model/attention.py` paged write and paged decode read (pure PyTorch gather) | `test_paged_attention.py` passes; equivalence test passes with the paged cache for a batch of 1 |
| **M4** Engine loop | 9-10 | `ModelRunner`, `Sampler`, `LLMEngine.step()` with static batching on the paged cache | Batch of 8 prompts: each output equals HF greedy for that prompt |
| **M5** Continuous batching | 11-13 | `Scheduler` with admission, finish, preemption by recompute | `test_scheduler.py` passes; equivalence holds with staggered arrivals and a tiny block pool that forces preemptions |
| **M6** Benchmarks | 14-16 | Metrics, `run_bench.py` matrix on a Colab GPU, `plot_results.py` | `results/*.json` and the four plots exist, with 3 trials each |
| **M7** Write-up | 17+ | README results section, limitations, resume bullets with measured numbers | Someone else can reproduce a plot from the README alone |

Rules while building:
- Never start a milestone before the previous exit test is green.
- Keep a `NOTES.md` with every bug you hit and its cause. The off-by-one bugs in section 3 of `ARCHITECTURE.md` are the ones interviewers ask about.
- Commit at every green exit test.
