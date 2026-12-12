import pytest

pytestmark = pytest.mark.skip(reason="M1 onward: this is the master correctness test")

PROMPTS = [
    "The capital of France is",
    "Once upon a time",
    "def fibonacci(n):",
    # add ~20 prompts of varied length
]


def test_engine_matches_hf_greedy():
    """For each prompt: HF greedy generate (fp32, CPU, max_new_tokens=32) vs the engine
    (SamplingParams(temperature=0, max_tokens=32), dtype float32). Token ids must be identical.
    If a rare mismatch appears, print the top-2 logit gap at the first differing position:
    a tiny gap is a near-tie, a large gap is a bug."""


def test_engine_matches_hf_with_staggered_arrivals_and_preemption():
    """Add requests at different times and use a tiny block pool so preemption happens.
    Outputs must still equal the HF greedy result for each prompt."""
