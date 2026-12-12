"""Token sampling. Milestone M4."""
import torch

from .config import SamplingParams


def sample(logits: torch.Tensor, params: list, generators: list) -> list:
    """Pick the next token for each row of `logits` ([B, vocab]).

    params[i] is a SamplingParams; generators[i] is a per-request torch.Generator (or None).
    Greedy when temperature == 0. Otherwise apply temperature, then top-k, then top-p, then
    sample with the request's generator so seeded requests are reproducible.
    Returns a list of B ints.
    """
    raise NotImplementedError("M4")
