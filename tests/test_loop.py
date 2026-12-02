import numpy as np

from retrain.loop import Policy, max_psi, simulate, week_batch


def test_batches_are_reproducible():
    a, b = week_batch(3), week_batch(3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_drift_grows_over_time():
    X0, _ = week_batch(0)
    assert max_psi(X0, week_batch(1)[0]) < max_psi(X0, week_batch(20)[0])


def test_loop_beats_a_model_that_is_never_retrained():
    timeline = simulate(weeks=16)
    with_loop = np.mean([r["auc_champion"] for r in timeline])
    static = np.mean([r["auc_never_retrained"] for r in timeline])
    assert with_loop > static + 0.02
    assert any(r["decision"] == "PROMOTED" for r in timeline)


def test_no_promotion_without_evidence():
    timeline = simulate(weeks=10, policy=Policy(min_gain=1.0))  # impossible gain required
    assert all(r["decision"] != "PROMOTED" for r in timeline)
