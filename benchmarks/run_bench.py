"""Milestone M6: run the benchmark matrix and write results/*.json.

Systems (see ARCHITECTURE.md section 7):
  hf_static | ours_contig_static | ours_paged_static | ours_contig_continuous | ours_paged_continuous
  (contiguous == block_size set to max_model_len)

TODO(M6):
  - argparse: --model, --dtype, --kv-budget-mb, --trials, --rates, --num-requests
  - for each system and request rate: replay make_workload(...), record RequestMetrics per request
  - save p50/p95/p99 TTFT and TPOT, throughput, preemptions, KV utilization, GPU name, versions
"""


def main() -> None:
    raise NotImplementedError("M6")


if __name__ == "__main__":
    main()
