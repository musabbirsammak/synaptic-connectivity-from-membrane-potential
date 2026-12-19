import numpy as np
from synconn.sim.simulate import simulate, network_stats
from synconn.sim.events import ground_truth_events


def test_unconnected_network_is_independent():
    rec = simulate(dict(model="fhn", N=6, T=1500, coupling_gain=0.0), seed=0)
    assert np.all(rec.W_true == 0)
    assert abs(network_stats(rec)["corr_mean"]) < 0.05


def test_single_excitatory_link_raises_target_voltage():
    rec = simulate(dict(model="fhn", N=8, T=3000), seed=1)
    j = int(np.flatnonzero(rec.is_exc & (rec.A.sum(0) > 0))[0])
    i = int(np.flatnonzero(rec.A[:, j])[0])
    k = (rec.spike_trains()[j] / rec.dt).astype(int)
    k = k[(k > 20) & (k < rec.V.shape[0] - 100)]
    sta = np.mean([rec.V[kk + 5:kk + 60, i].mean() - rec.V[kk - 20:kk, i].mean() for kk in k])
    assert sta > 0


def test_events_follow_presynaptic_spikes():
    rec = simulate(dict(model="fhn", N=8, T=2000), seed=2)
    ev = ground_truth_events(rec, include_background=False)
    X, Y = ev["X"], ev["Y"]
    for j in np.flatnonzero(rec.A.any(0)):
        for i in np.flatnonzero(rec.A[:, j]):
            t = np.flatnonzero(X[:-1, j])
            assert np.all(Y[t + 1, i] != 0)


def test_hh_runs_and_fires():
    rec = simulate(dict(model="hh", N=5, T=1000), seed=0)
    assert rec.firing_rates_hz().mean() > 0.5


def test_detection_tools_on_ground_truth():
    from synconn.sim.events import detection_quality, auto_lags, widen_lags
    rec = simulate(dict(model="fhn", N=8, T=2000), seed=3)
    ev = ground_truth_events(rec)
    q = detection_quality(ev, ev)
    assert q["precision_exc"] == 1.0 and q["recall_exc"] == 1.0
    assert tuple(auto_lags(ev)) == (1, 1)            # ground truth: spike -> PSP one bin later
    w = widen_lags(ev, (1, 3))
    t = np.flatnonzero(ev["X"][:, 0])[0]
    assert w["X"][t:t + 3, 0].all()                  # spike visible for 3 bins in the shifted window


def test_template_detector_finds_synthetic_psps():
    from synconn.sim.events import psp_template, clements_bekkers
    rng = np.random.default_rng(0)
    v = 0.02 * rng.normal(size=20000)
    T = psp_template(0.1, 2, 10)
    for t0 in (3000, 12000):
        v[t0:t0 + len(T)] += 0.3 * T
    c = clements_bekkers(v, T)
    for t0 in (3000, 12000):                         # a strong peak right at each true onset
        assert c[t0 - 3:t0 + 4].max() > 0.8 * c.max()
    quiet = np.ones(len(c), bool)
    for t0 in (3000, 12000):
        quiet[t0 - len(T):t0 + len(T)] = False
    assert c[quiet].max() < 0.5 * c.max()            # and nothing comparable elsewhere
