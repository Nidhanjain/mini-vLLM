"""LLMEngine: ties the scheduler, model runner and sampler together. Milestones M4-M5."""
from dataclasses import dataclass

from .config import EngineConfig, SamplingParams


@dataclass
class RequestOutput:
    request_id: int
    text: str
    token_ids: list
    finished: bool


class LLMEngine:
    def __init__(self, config: EngineConfig):
        self.config = config
        # TODO(M4): tokenizer, model + weights, KVCachePool, BlockAllocator, Scheduler, ModelRunner
        # num_blocks = num_blocks_for_budget(kv_budget_mb * 2**20, block_size, kv_bytes_per_token(...))

    def add_request(self, prompt: str, params: SamplingParams, arrival_time: float = None) -> int:
        """Tokenize, create a Sequence, hand it to the scheduler. Returns the request id."""
        raise NotImplementedError("M4")

    def step(self) -> list:
        """One engine iteration.

        schedule() -> prepare batch -> forward -> sample -> append tokens ->
        record first_token_time -> check should_stop -> finish() and free blocks.
        Returns a list of RequestOutput for sequences that produced output this step.
        """
        raise NotImplementedError("M4")

    def generate(self, prompts: list, params: SamplingParams) -> list:
        """Convenience wrapper: add all prompts, loop step() until nothing is unfinished."""
        raise NotImplementedError("M4")
