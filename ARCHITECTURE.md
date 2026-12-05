# Mini vLLM: architecture

An educational LLM inference engine built around two ideas from vLLM:

1. **Paged KV cache**: KV memory is split into fixed-size blocks that are allocated on demand, instead of reserving `max_len` tokens per request.
2. **Continuous (iteration-level) batching**: the scheduler admits and retires requests at every decode step, instead of waiting for a whole batch to finish.

Target model: **GPT-2 small (124M)** first, optionally TinyLlama or Qwen later (needs RoPE and grouped-query attention).

## 1. Scope and honest claims

**In scope:** own GPT-2 forward pass, block allocator, KV pool, scheduler with preemption, sampler, metrics, benchmark suite.

**Out of scope:** multi-GPU, quantization, speculative decoding, matching vLLM's raw speed (vLLM uses custom CUDA attention kernels; the pure-PyTorch gather path here will be slower per step).

**What you can legitimately claim, once measured:** under a fixed KV-memory budget and a workload with variable lengths, paging plus continuous batching gives higher concurrency and throughput and lower queueing delay than static batching. Call the project "mini" or "educational" everywhere.

## 2. System overview

```
client / benchmark ──add_request(prompt, SamplingParams)──► LLMEngine
                                                              │
              ┌───────────────────────┬───────────────────────┤
              ▼                       ▼                       ▼
         Scheduler  ◄──────►  BlockAllocator            ModelRunner
     (queues, policy,        (free list, ref counts,   (builds input_ids,
      preemption)             block tables)             positions, slot_mapping,
              │                       │                 block_tables)
              │                       ▼                       │
              │                 KVCachePool  ◄────────────────┤
              │                (GPU tensors)                  ▼
              │                       ▲                 GPT-2 forward
              │                       └──────────────  (paged attention)
              │                                               │ logits
              ▼                                               ▼
     SchedulerOutput ───────────────────────────────►  Sampler ─► next tokens
                                                              │
        RequestOutput stream ◄── engine updates sequences ◄───┘
                                 (EOS / max_tokens → free blocks)
```

Only `KVCachePool`, `ModelRunner`, `GPT2` and `Sampler` touch the GPU. `Scheduler` and `BlockAllocator` are pure Python bookkeeping, so they are easy to unit test without a GPU.

## 3. Request lifecycle and length bookkeeping

States: `WAITING → RUNNING → FINISHED` (a preempted sequence goes back to `WAITING` and is re-prefilled).

Notation: `T = len(seq)` (prompt tokens plus generated tokens), `bs = block_size`, `cached = seq.num_computed_tokens` (tokens whose K/V are in the cache).

1. **add_request**: tokenize, create `Sequence(WAITING, cached=0)`, append to the waiting queue.
2. **Prefill step**: allocate `ceil(T/bs)` blocks, run all `T` tokens through the model, write K/V into the blocks (`cached = T`), sample one token from the last position, append it (now `T+1` tokens, `cached = T`).
3. **Decode step** (repeats): the input is the *last* token, at position `len(seq) - 1`. Its K/V are written to slot `block_table[(len-1)//bs]*bs + (len-1)%bs`, and attention covers all `len` tokens including itself. A **new block is needed exactly when `(len-1) % bs == 0`**. After the step, `cached = len - 1` becomes `len`, then the sampled token is appended.
4. **Finish**: EOS, a stop token, or `max_tokens` reached. Free all of the sequence's blocks immediately.
5. **Preempt (recompute)**: free all blocks, set `cached = 0`, push to the *front* of the waiting queue. On re-admission the prefill covers prompt plus tokens generated so far (`T` grows).

Keep this invariant table in your head; most bugs in this project are off-by-one errors here.

## 4. Components

### 4.1 BlockAllocator (`block_allocator.py`)
CPU-side pool of physical block ids `0..num_blocks-1`.
- API: `allocate() -> int`, `free(block_id)`, `can_allocate(n)`, `num_free_blocks`.
- Invariants: each block is in exactly one of {free, allocated}; no double free; `num_free + num_allocated == num_blocks` always.
- Stretch: reference counts per block, enabling prefix sharing and copy-on-write.
- A sequence owns a `block_table: list[int]` mapping logical block index to physical block id.

### 4.2 KVCachePool (`kv_cache.py`)
Per layer, two tensors: `k_cache[layer]` and `v_cache[layer]`, each `[num_blocks, block_size, n_heads, head_dim]`.
- Writing: flatten the first two dims and `index_copy_` along a `slot_mapping` (flat slot id per new token).
- `slot = block_table[pos // bs] * bs + pos % bs` (implemented and tested as `slot_ids`).
- `num_blocks` comes from a memory budget (see section 5), not a hardcoded number.

### 4.3 Scheduler (`scheduler.py`)
Queues: `waiting` (FCFS deque), `running` (list ordered by arrival). Per step it returns a `SchedulerOutput(prefill_seqs, decode_seqs)`.

```
schedule():
    # static mode (ablation): admit only when `running` is empty
    admitted = []
    budget = max_num_batched_tokens
    while waiting and len(running) + len(admitted) < max_num_seqs:
        seq = waiting[0]
        need = blocks_needed(len(seq), bs)
        if len(seq) > budget or free_blocks < need + watermark: break
        allocate `need` blocks; seq.status = RUNNING; admitted.append(popleft)
        budget -= len(seq)
    if admitted:
        return SchedulerOutput(prefill=admitted, decode=[])        # prefill-only step

    # decode step: every running seq must be able to write one more token
    for seq in running (oldest first):
        while seq needs a new block and no block is free:
            victim = running[-1]                                    # latest arrival
            preempt(victim)                                         # recompute mode
            if victim is seq: break
        if seq still running and needs a new block: allocate
    return SchedulerOutput(prefill=[], decode=list(running))
```

Design notes:
- **Prefill priority** (a step is all-prefill or all-decode) is the simplest policy. Its cost is that long prefills stall decoding and spike per-token latency. Chunked prefill is a stretch goal.
- `watermark` (about 1% of blocks) keeps a reserve so running sequences can keep growing instead of being preempted right after admission.
- **Preemption by recompute** is simpler than swapping KV to CPU memory. Track `num_preemptions` per sequence and report it.
- FCFS can starve long prompts when the system is saturated; note it as a known limitation.

### 4.4 ModelRunner (`model_runner.py`)
Turns scheduler output into tensors and calls the model.
- **Prefill batch:** `input_ids [N_tokens]`, `positions [N_tokens]`, `slot_mapping [N_tokens]`, `seq_lens [B]`. Version 1 may loop over sequences (batch of 1); version 2 packs sequences with a block-diagonal causal mask.
- **Decode batch:** `input_ids [B]`, `positions [B]`, `slot_mapping [B]`, `block_tables [B, max_blocks]` (padded with any valid id, masked out), `seq_lens [B]`.

### 4.5 Paged attention (`model/attention.py`)
- **Reference (dense):** `F.scaled_dot_product_attention(q, k, v, is_causal=True)` on contiguous tensors. Used only to verify the paged path.
- **Paged decode, pure PyTorch (v1):**
  ```
  k = k_cache[layer][block_tables]          # [B, max_blocks, bs, H, D]
  k = k.reshape(B, max_blocks * bs, H, D)   # same for v
  mask = arange(max_blocks * bs)[None] < seq_lens[:, None]
  scores = einsum("bhd,bthd->bht", q, k) / sqrt(D)
  scores = scores.masked_fill(~mask[:, None, :], -inf)
  out = einsum("bht,bthd->bhd", softmax(scores, -1), v)
  ```
  The cost is gathering padded blocks for the longest sequence in the batch. That waste is the honest reason this is slower than vLLM's kernel.
- **Optimization path (stretch):** a Triton kernel that reads blocks directly via the block table.

### 4.6 Sampler (`sampler.py`)
Greedy, temperature, top-k, top-p. Use a per-request `torch.Generator` seeded from `SamplingParams.seed` so results are reproducible. Greedy is what the equivalence tests use.

### 4.7 LLMEngine (`engine.py`)
`step()`: `scheduler.schedule()` → `ModelRunner` → `Sampler` → append tokens, record timestamps (first token, finish), check stop conditions, free blocks of finished sequences, emit outputs. `generate(prompts, params)` loops `step()` until nothing is unfinished.

### 4.8 Metrics (`metrics.py`)
Per request: TTFT (arrival to first token, **including queueing**), TPOT (time per output token after the first), end-to-end latency. Engine-level: KV blocks used vs total, internal fragmentation, preemption count, max concurrent sequences.

## 5. Sizing math (GPT-2 small, fp16)

- KV bytes per token = `2 (K and V) × layers × heads × head_dim × dtype_bytes` = `2 × 12 × 12 × 64 × 2` = **36,864 bytes (36 KiB)**.
- One 16-token block = 576 KiB.
- GPT-2's context limit is 1,024 tokens, so reserving the maximum per request costs 36 MiB.
- Number of blocks = `budget_bytes // (block_size × bytes_per_token)`. On a 16 GB T4 you will not run out of KV memory at default sizes, so **set a deliberately small KV budget (for example 128-512 MB)** in benchmarks. Otherwise memory is never the bottleneck and paging shows no benefit.

## 6. Correctness and tests

| Test | What it proves |
|---|---|
| `test_equivalence_hf.py` | Greedy tokens from the engine equal HF `generate` on the same prompts. This is the master test; run it in **fp32 on CPU** for exactness. |
| `test_paged_attention.py` | Paged decode attention equals dense attention on random tensors for varied lengths and block sizes. |
| `test_block_allocator.py` | Invariants hold under random allocate and free (fuzz); no leaks after a full run. |
| `test_scheduler.py` | Token and sequence budgets are respected; preemption frees blocks and the request still finishes; FCFS order for admission. |
| `test_workloads.py`, `test_sizing_metrics.py` | Already real and passing; they give you a green start. |

If a rare mismatch appears in fp16, look at the logit gap at the first divergent position: near-ties can flip under different reduction orders. A mismatch with a large gap is a real bug.

## 7. Benchmark design

Same workload (seeded Poisson arrivals, lognormal prompt and output lengths) for every system.

| System | block_size | batching | What it isolates |
|---|---|---|---|
| HF `generate` | n/a | static, padded | Common baseline |
| ours, contiguous + static | `max_model_len` | static | Engine overhead with no paging benefit |
| ours, paged + static | 16 | static | Effect of paging |
| ours, contiguous + continuous | `max_model_len` | continuous | Effect of scheduling |
| ours, paged + continuous | 16 | continuous | Full system |

Setting `block_size = max_model_len` makes every request own exactly one block, which behaves like contiguous pre-allocation. That gives you the ablation through config alone.

**Metrics:** output tokens/sec, request throughput, TTFT and TPOT at p50/p95/p99, KV utilization, internal fragmentation, preemption count, max concurrent sequences.

**Plots to produce:**
1. Throughput vs request rate for each system.
2. p95 TTFT vs request rate.
3. Max concurrent sequences vs KV budget (shows the paging benefit).
4. Block-size sweep: fragmentation vs gather overhead (try 4, 8, 16, 32, 64).

**Measurement hygiene:** warm-up runs, `torch.cuda.synchronize()` around timed regions, exclude model load, 3 trials with mean and std, record the GPU model and library versions. CPU timings are fine for correctness work and must never be reported as GPU results.

## 8. Gotchas

- HF GPT-2 stores weights in `Conv1D` layers shaped `[in, out]`. Transpose when loading into `nn.Linear`.
- `attn.c_attn` is a fused QKV projection: split the 2304-wide output into three 768-wide parts, then reshape into heads.
- The activation is `gelu_new` (tanh approximation): `F.gelu(x, approximate="tanh")`.
- The output head is tied to the token embedding (`wte`).
- Positions are learned absolute embeddings with a maximum of 1,024. Enforce `prompt_len + max_tokens <= 1024`.
- Batched decode needs a per-sequence positions tensor, because every sequence is at a different position.
- HF baseline: GPT-2 has no pad token. Set `tokenizer.pad_token = tokenizer.eos_token`, use `padding_side="left"`, and pass the attention mask.
- T4 GPUs do not accelerate bf16. Use fp16 on Colab and fp32 for equivalence tests.
- Do not count tokens generated after EOS in throughput.

## 9. Stretch goals (only after the benchmarks are done)

1. Prefix caching with reference counts and copy-on-write.
2. Chunked prefill to reduce decode stalls.
3. Triton paged-attention kernel.
4. FastAPI server with streaming (SSE).
5. A second model with RoPE and grouped-query attention.

## 10. Resume framing (use only measured numbers)

- Built a mini LLM inference engine in PyTorch with a paged KV-cache allocator and a continuous-batching scheduler (preemption by recompute) for GPT-2; greedy outputs match HuggingFace on N test prompts.
- Under a fixed KV-memory budget on a T4 GPU, sustained **X×** more concurrent sequences and **Y×** throughput than HuggingFace static batching (benchmarks and plots in repo).
- Quantified the block-size trade-off between internal fragmentation and gather overhead.

Fill X and Y only after you have run the benchmark matrix. A placeholder left on a submitted resume is worse than no bullet.
