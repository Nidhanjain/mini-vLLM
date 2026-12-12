import pytest

pytestmark = pytest.mark.skip(reason="M3: implement write_kv and paged_decode_attention")


def test_paged_decode_matches_dense():
    """import torch inside the test. For random q/k/v, several seq lengths and block sizes (4, 16, 64):
    scatter K/V into a randomly permuted block pool with write_kv, then check
    paged_decode_attention(...) equals the dense reference for the last query position
    (torch.allclose, atol around 1e-5 in fp32)."""


def test_block_table_padding_is_ignored():
    """Pad block_tables with an arbitrary valid id: the result must not change."""
