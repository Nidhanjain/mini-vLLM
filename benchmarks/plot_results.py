"""Milestone M6: turn results/*.json into the four plots.

  1. throughput vs request rate (per system)
  2. p95 TTFT vs request rate
  3. max concurrent sequences vs KV budget
  4. block-size sweep: internal fragmentation vs gather overhead
Save PNGs to results/. Use error bars (std over trials).
"""


def main() -> None:
    raise NotImplementedError("M6")


if __name__ == "__main__":
    main()
