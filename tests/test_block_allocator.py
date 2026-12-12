import pytest

pytestmark = pytest.mark.skip(reason="M2: implement BlockAllocator, then remove this line")


def test_allocate_returns_unique_ids():
    """Allocate every block: ids are distinct and cover range(num_blocks); the next allocate raises."""


def test_free_returns_block_to_pool():
    """allocate, free, allocate again: num_free_blocks goes n -> n-1 -> n -> n-1."""


def test_double_free_raises():
    """Freeing a block that is not allocated must raise."""


def test_fuzz_no_leaks_or_duplicates():
    """Random allocate/free sequence (seeded). After freeing everything num_free_blocks == num_blocks,
    and at no point is a block handed out twice."""
