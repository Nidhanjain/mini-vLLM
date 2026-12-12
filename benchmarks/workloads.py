"""Synthetic workload generator. Deterministic for a given seed."""
import math
import random
from dataclasses import dataclass


@dataclass
class WorkloadRequest:
    request_id: int
    arrival_time: float   # seconds since the benchmark started
    prompt_len: int
    output_len: int


def _lognormal_len(rng: random.Random, mean: float, sigma: float = 0.8, lo: int = 4) -> int:
    mu = math.log(mean) - sigma ** 2 / 2   # chosen so that E[X] == mean
    return max(lo, int(rng.lognormvariate(mu, sigma)))


def make_workload(num_requests: int, request_rate: float, seed: int = 0,
                  prompt_mean: int = 128, output_mean: int = 128,
                  max_total_len: int = 1024) -> list:
    """Poisson arrivals at `request_rate` requests/second (float('inf') puts everything at t=0).

    Prompt and output lengths are lognormal and clipped so that
    prompt_len + output_len <= max_total_len (GPT-2's context window).
    """
    rng = random.Random(seed)
    t = 0.0
    out = []
    for i in range(num_requests):
        if request_rate != float("inf"):
            t += rng.expovariate(request_rate)
        prompt_len = min(_lognormal_len(rng, prompt_mean), max_total_len - 8)
        output_len = min(_lognormal_len(rng, output_mean), max_total_len - prompt_len)
        out.append(WorkloadRequest(i, t, prompt_len, max(1, output_len)))
    return out
