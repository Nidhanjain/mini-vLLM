"""Physical block pool for the KV cache (CPU-side bookkeeping only). Milestone M2."""


class OutOfBlocksError(RuntimeError):
    pass


def slot_ids(block_table: list, start: int, end: int, block_size: int) -> list:
    """Flat KV-cache slot index for each token position in [start, end).

    slot = block_table[pos // block_size] * block_size + pos % block_size
    """
    return [block_table[p // block_size] * block_size + (p % block_size) for p in range(start, end)]


class BlockAllocator:
    """Fixed-size pool of physical block ids 0..num_blocks-1.

    Invariants (write tests for each):
      I1  every block id is in exactly one of {free, allocated}
      I2  allocate() never returns a block that is currently allocated
      I3  free() of a block that is not allocated raises
      I4  num_free_blocks + num_allocated == num_blocks at all times
    Stretch: per-block reference counts for prefix sharing and copy-on-write.
    """

    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        # TODO(M2): free list (deque or list) and allocated set / refcount dict

    @property
    def num_free_blocks(self) -> int:
        raise NotImplementedError("M2")

    def can_allocate(self, n: int) -> bool:
        raise NotImplementedError("M2")

    def allocate(self) -> int:
        """Return a free block id, or raise OutOfBlocksError."""
        raise NotImplementedError("M2")

    def free(self, block_id: int) -> None:
        raise NotImplementedError("M2")
