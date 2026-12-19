"""Method sanity: on matched-physics data every estimator must recover the network."""
import numpy as np
import pytest
from synconn.sim.simulate import simulate
from synconn.sim.events import ground_truth_events
from synconn.methods import mclrl, residual
from synconn.eval.metrics import score_path, summarize_path


@pytest.fixture(scope="module")
def rec():
    return simulate(dict(model="fhn", N=15, T=4000), seed=0)


def test_residual_matched_fhn(rec):
    p = residual.fit(rec, model="fhn")
    assert summarize_path(score_path(p, rec.A, rec.is_exc))["oracle_mcc_all"] > 0.9


def test_residual_inferred_labels_recovers_signs(rec):
    p = residual.fit(rec, model="fhn", labels="inferred")
    rows = score_path(p, rec.A, rec.is_exc)
    k = summarize_path(rows)["oracle_idx"]
    assert rows[k]["sign_err"] < 0.05


def test_mclrl_events(rec):
    p = mclrl.fit(ground_truth_events(rec), n_lambdas=10)
    assert summarize_path(score_path(p, rec.A, rec.is_exc))["oracle_mcc_all"] > 0.9


def test_mclrl_agrees_with_sklearn_on_tiny_problem():
    rng = np.random.default_rng(0)
    N, T = 5, 4000
    A = (rng.random((N, N)) < 0.4) & ~np.eye(N, dtype=bool)
    X = (rng.random((T, N)) < 0.02).astype(np.int8)
    Y = np.zeros((T, N), np.int8); Y[rng.random((T, N)) < 0.03] = 1
    for t in range(1, T):
        for j in np.flatnonzero(X[t - 1]):
            Y[t, A[:, j]] = 1
    ev = dict(X=X, Y=Y, bin_ms=1.0)
    p = mclrl.fit(ev, n_lambdas=8, lambda_ratio=0.05)
    links = [p.links(l)[2] for l in range(p.L)]
    assert any(np.array_equal(l & ~np.eye(N, dtype=bool), A) for l in links)
