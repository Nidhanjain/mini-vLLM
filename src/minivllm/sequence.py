"""Sequence state. Read section 3 of ARCHITECTURE.md before changing the length bookkeeping."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .config import SamplingParams


class SequenceStatus(Enum):
    WAITING = "waiting"      # also used for preempted sequences awaiting re-prefill
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    seq_id: int
    prompt_token_ids: list
    sampling_params: SamplingParams
    arrival_time: float = 0.0
    output_token_ids: list = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: list = field(default_factory=list)   # logical block index -> physical block id
    num_computed_tokens: int = 0                      # tokens whose K/V are in the cache
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    num_preemptions: int = 0

    def __len__(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def token_ids(self) -> list:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_prefill(self) -> bool:
        """True when nothing is cached yet, so the whole sequence must be (re)processed."""
        return self.num_computed_tokens == 0

    def should_stop(self, eos_token_id: int) -> bool:
        if not self.output_token_ids:
            return False
        last = self.output_token_ids[-1]
        if last == eos_token_id or last in self.sampling_params.stop_token_ids:
            return True
        return len(self.output_token_ids) >= self.sampling_params.max_tokens
