"""Physical KV tensors on the device. Milestone M2/M3."""
import torch


class KVCachePool:
    """Owns the K and V tensors for every layer.

    k_cache[layer] and v_cache[layer] are each [num_blocks, block_size, num_heads, head_dim].
    Writes use a flat slot_mapping (see block_allocator.slot_ids): view the first two dims
    as [num_blocks * block_size] and index_copy_ the new K/V rows into those slots.
    """

    def __init__(self, num_layers: int, num_blocks: int, block_size: int,
                 num_heads: int, head_dim: int, dtype: torch.dtype, device: str):
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        # TODO(M2): allocate k_cache / v_cache lists of tensors (torch.zeros, on `device`)

    def write(self, layer: int, slot_mapping: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store k, v of shape [num_new_tokens, num_heads, head_dim] at the given flat slots."""
        raise NotImplementedError("M3")
