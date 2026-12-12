"""Attention: dense reference and paged versions. Milestones M1 and M3."""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class AttentionContext:
    mode: str                                     # "prefill" | "decode"
    slot_mapping: torch.Tensor                    # flat slot id for each new token's K/V write
    block_size: int = 16
    block_tables: Optional[torch.Tensor] = None   # decode: [B, max_blocks]
    seq_lens: Optional[torch.Tensor] = None       # decode: [B] tokens including the new one


def dense_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Reference implementation on contiguous tensors. q, k, v: [batch, heads, seq, head_dim].

    Used in M1 and as the ground truth for test_paged_attention.py.
    """
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def write_kv(k_cache_layer: torch.Tensor, v_cache_layer: torch.Tensor,
             slot_mapping: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    """Scatter new K/V ([num_new_tokens, heads, head_dim]) into one layer's block tensors.

    Hint: view the cache as [num_blocks * block_size, heads, head_dim] and index_copy_ on dim 0.
    """
    raise NotImplementedError("M3")


def paged_decode_attention(q: torch.Tensor, k_cache_layer: torch.Tensor, v_cache_layer: torch.Tensor,
                           block_tables: torch.Tensor, seq_lens: torch.Tensor,
                           block_size: int) -> torch.Tensor:
    """One new query token per sequence attends over its cached K/V.

    q: [B, heads, head_dim]; returns [B, heads, head_dim].
    Pure-PyTorch plan: gather k_cache_layer[block_tables] -> [B, max_blocks, bs, H, D],
    flatten blocks, mask positions >= seq_lens, softmax, weighted sum of V.
    See ARCHITECTURE.md section 4.5.
    """
    raise NotImplementedError("M3")
