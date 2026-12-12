# Running benchmarks on Colab

1. Runtime > Change runtime type > T4 GPU.
2. In a cell:

```bash
!git clone https://github.com/<your-username>/mini-vllm.git
%cd mini-vllm
!pip install -q -e ".[bench]"
!nvidia-smi
```

3. Run the benchmark matrix (after M6 is implemented):

```bash
!python benchmarks/run_bench.py --model gpt2 --dtype float16 --kv-budget-mb 256 --trials 3
!python benchmarks/plot_results.py
```

4. Download `results/` before the session ends. Colab disks are temporary.

Rules for honest numbers:
- Record the GPU name (`nvidia-smi`) and library versions with every result file.
- Set a small KV budget (128-512 MB), otherwise memory is never the bottleneck.
- Use fp16 on a T4. Use fp32 on CPU only for correctness tests.
