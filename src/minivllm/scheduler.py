"""Continuous-batching scheduler with preemption by recompute. Milestone M5.

Pure Python: no torch, no GPU. The pseudocode is in ARCHITECTURE.md section 4.3.
"""
from collections import deque
from dataclasses import dataclass, field

from .block_allocator import BlockAllocator
from .config import SchedulerConfig
from .sequence import Sequence


@dataclass
class SchedulerOutput:
    prefill_seqs: list = field(default_factory=list)
    decode_seqs: list = field(default_factory=list)
    preempted_seqs: list = field(default_factory=list)   # for metrics and tests


class Scheduler:
    """Queues: `waiting` (FCFS deque) and `running` (list ordered by arrival).

    Policy summary:
      - batching == "continuous": admit new requests at every step.
      - batching == "static": admit only when `running` is empty (ablation baseline).
      - A step is either all-prefill or all-decode (prefill priority).
      - If a running sequence needs a new block and none is free, preempt the
        latest-arrived running sequence (free its blocks, push it to the front of `waiting`).
    """

    def __init__(self, config: SchedulerConfig, allocator: BlockAllocator):
        self.config = config
        self.allocator = allocator
        self.waiting: deque = deque()
        self.running: list = []

    def add_sequence(self, seq: Sequence) -> None:
        raise NotImplementedError("M5")

    def schedule(self) -> SchedulerOutput:
        raise NotImplementedError("M5")

    def finish(self, seq: Sequence) -> None:
        """Free the sequence's blocks and remove it from `running`."""
        raise NotImplementedError("M5")

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)
