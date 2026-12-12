"""Pure arithmetic helpers for KV-cache sizing. Torch-free and fully tested."""


def kv_bytes_per_token(num_layers: int, num_heads: int, head_dim: int, dtype_bytes: int = 2) -> int:
    """K and V, for every layer. GPT-2 small in fp16: 2 * 12 * 12 * 64 * 2 = 36,864 bytes."""
    return 2 * num_layers * num_heads * head_dim * dtype_bytes


def num_blocks_for_budget(budget_bytes: int, block_size: int, bytes_per_token: int) -> int:
    """How many whole blocks fit in a memory budget."""
    return budget_bytes // (block_size * bytes_per_token)


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """ceil(num_tokens / block_size)."""
    return -(-num_tokens // block_size)
