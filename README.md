# mini-vllm

An educational LLM inference engine with a **paged KV-cache allocator** and a **continuous-batching scheduler**, built on GPT-2 small. Inspired by vLLM; not a replacement for it.

> Status: scaffold. See `MILESTONES.md` for the build order and `ARCHITECTURE.md` for the design.

## Progress

- [ ] M0 baselines
- [ ] M1 own GPT-2 forward matches HuggingFace
- [ ] M2 block allocator
- [ ] M3 paged attention
- [ ] M4 engine loop
- [ ] M5 continuous batching and preemption
- [ ] M6 benchmarks
- [ ] M7 write-up

## Quickstart

```bash
conda create -n minivllm python=3.11 -y
conda activate minivllm
pip install -e ".[dev,bench]"
pytest -q          # milestone tests start out skipped
```

Develop and test correctness on CPU. Run benchmarks on a GPU (free Colab T4 works; see `docs/colab.md`).

## Layout

```
src/minivllm/      engine, scheduler, allocator, KV pool, model, sampler, metrics
benchmarks/        workload generator, HF baseline, benchmark runner, plots
tests/             unit and equivalence tests
results/           benchmark outputs
```

## Results

_To be filled in after M6, with measured numbers only._

## Limitations

- Pure-PyTorch paged attention (gather-based) is slower per step than vLLM's CUDA kernels.
- Single GPU, single model family, no quantization.
