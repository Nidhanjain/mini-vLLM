from benchmarks.workloads import make_workload


def test_same_seed_is_deterministic():
    a = make_workload(50, request_rate=4.0, seed=1)
    b = make_workload(50, request_rate=4.0, seed=1)
    assert a == b


def test_different_seed_differs():
    assert make_workload(50, 4.0, seed=1) != make_workload(50, 4.0, seed=2)


def test_arrivals_are_non_decreasing():
    reqs = make_workload(200, request_rate=10.0, seed=0)
    times = [r.arrival_time for r in reqs]
    assert times == sorted(times)


def test_lengths_fit_context_window():
    for r in make_workload(500, request_rate=10.0, seed=3):
        assert r.prompt_len >= 4 and r.output_len >= 1
        assert r.prompt_len + r.output_len <= 1024


def test_infinite_rate_means_all_arrive_at_zero():
    assert all(r.arrival_time == 0.0 for r in make_workload(20, float("inf")))
