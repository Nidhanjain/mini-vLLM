"""Builds batch tensors from scheduler output and runs the model. Milestone M4."""
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class InputBatch:
    input_ids: torch.Tensor                      # prefill: [N_tokens]; decode: [B]
    positions: torch.Tensor                      # same shape as input_ids
    slot_mapping: torch.Tensor                   # flat KV slot for each new token
    seq_lens: torch.Tensor                       # [B]
    block_tables: Optional[torch.Tensor] = None  # decode only: [B, max_blocks], padded with a valid id
    is_prefill: bool = True


class ModelRunner:
    def __init__(self, model, kv_pool, block_size: int, device: str):
        self.model = model
        self.kv_pool = kv_pool
        self.block_size = block_size
        self.device = device

    def prepare_prefill(self, seqs: list) -> InputBatch:
        """Version 1: process sequences one at a time. Version 2: pack with a block-diagonal mask."""
        raise NotImplementedError("M4")

    def prepare_decode(self, seqs: list) -> InputBatch:
        """Input is each sequence's last token at position len(seq) - 1 (see ARCHITECTURE.md section 3)."""
        raise NotImplementedError("M4")

    @torch.no_grad()
    def execute(self, batch: InputBatch) -> torch.Tensor:
        """Run the model and return logits for the last position of each sequence: [B, vocab]."""
        raise NotImplementedError("M4")
