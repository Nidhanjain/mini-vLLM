import pytest

pytestmark = pytest.mark.skip(reason="M5: implement Scheduler")


def test_respects_token_and_sequence_budgets():
    """Never admit more than max_num_seqs, and never more than max_num_batched_tokens of prefill."""


def test_admission_is_fcfs():
    """With plenty of memory, sequences are admitted in arrival order."""


def test_static_mode_waits_for_running_to_drain():
    """batching == 'static': nothing is admitted while any sequence is running."""


def test_preemption_frees_blocks_and_request_still_finishes():
    """Tiny block pool: a running sequence needs a block, none is free -> latest arrival is preempted,
    its blocks are freed, it re-enters `waiting` at the front, and eventually completes."""


def test_all_blocks_returned_at_end():
    """After every sequence finishes, allocator.num_free_blocks == num_blocks."""
