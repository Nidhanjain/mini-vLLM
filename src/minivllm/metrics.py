"""Latency and memory metrics. Torch-free so they are cheap to test."""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class RequestMetrics:
    arrival_time: float
    first_token_time: Optional[float]
    finish_time: Optional[float]
    num_output_tokens: int

    @property
    def ttft(self) -> float:
        """Time to first token, measured from arrival (so it includes queueing)."""
        return self.first_token_time - self.arrival_time

    @property
    def e2e(self) -> float:
        return self.finish_time - self.arrival_time

    @property
    def tpot(self) -> float:
        """Average time per output token after the first."""
        if self.num_output_tokens <= 1:
            return 0.0
        return (self.finish_time - self.first_token_time) / (self.num_output_tokens - 1)


def percentile(values: list, q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty list")
    v = sorted(values)
    k = (len(v) - 1) * q / 100.0
    f = math.floor(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def internal_fragmentation(seq_lens: list, block_size: int) -> float:
    """Fraction of allocated KV slots that hold no token (waste in each sequence's last block)."""
    allocated = sum(-(-n // block_size) * block_size for n in seq_lens)
    if allocated == 0:
        return 0.0
    return (allocated - sum(seq_lens)) / allocated
