import pytest

from minivllm.block_allocator import slot_ids
from minivllm.metrics import RequestMetrics, internal_fragmentation, percentile
from minivllm.sizing import blocks_needed, kv_bytes_per_token, num_blocks_for_budget


def test_gpt2_kv_bytes_per_token():
    assert kv_bytes_per_token(12, 12, 64, 2) == 36864


def test_num_blocks_for_budget_is_largest_that_fits():
    per_block = 16 * 36864
    n = num_blocks_for_budget(10**10, 16, 36864)
    assert n * per_block <= 10**10 < (n + 1) * per_block


@pytest.mark.parametrize("tokens,expected", [(0, 0), (1, 1), (16, 1), (17, 2), (32, 2), (33, 3)])
def test_blocks_needed(tokens, expected):
    assert blocks_needed(tokens, 16) == expected


def test_slot_ids_cross_block_boundary():
    assert slot_ids([7, 3], 0, 7, 4) == [28, 29, 30, 31, 12, 13, 14]
    assert slot_ids([7, 3], 2, 5, 4) == [30, 31, 12]


def test_request_metrics():
    m = RequestMetrics(arrival_time=0.0, first_token_time=0.5, finish_time=2.5, num_output_tokens=5)
    assert m.ttft == 0.5
    assert m.e2e == 2.5
    assert m.tpot == 0.5


def test_tpot_single_token_is_zero():
    assert RequestMetrics(0.0, 0.2, 0.2, 1).tpot == 0.0


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4


def test_internal_fragmentation():
    assert internal_fragmentation([16], 16) == 0.0
    assert internal_fragmentation([17], 16) == pytest.approx(15 / 32)
    assert internal_fragmentation([], 16) == 0.0
