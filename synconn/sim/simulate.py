"""Generate ground-truth recordings from a config dict (see configs/*.yaml, key `data`).

Example
    from synconn.sim.simulate import simulate
    rec = simulate(dict(model="fhn", N=20, topology="random", p=0.3, T=5000), seed=0)
"""
from __future__ import annotations

import numpy as np

from ..models import get_model
from ..networks import make_topology, make_weights
from .core import run_network, finish

# Defaults tuned so that networks are excitable, noise-driven and asynchronous with
# sparse firing (a few spikes/s-equivalent) and visible PSPs -- the regime of Nieus et al.
SIM_DEFAULTS = {
    "fhn": dict(dt=0.02, store_every=5, g_exc=0.03, g_inh=0.08, g_bg=0.05, bg_rate=0.03,
                beta_bg=0.2, shared_rate=0.0, I0=0.1, noise_sd=0.02, t_unit_ms=1.0,
                syn_delay=0.0, discard=100.0),
    "hh": dict(dt=0.025, store_every=4, g_exc=0.05, g_inh=0.15, g_bg=0.04, bg_rate=0.03,
               beta_bg=0.2, shared_rate=0.0, I0=1.5, noise_sd=0.0, t_unit_ms=1.0,
               syn_delay=0.0, discard=100.0),
}


def simulate(cfg, seed=0):
    cfg = dict(cfg)
    model_name = cfg.get("model", "fhn")
    if model_name == "ht":
        raise ValueError("Hill-Tononi data are produced by sim_nest/nest_ht.py in the `sim` env")
    sim = dict(SIM_DEFAULTS[model_name], **cfg.get("sim", {}))
    model = get_model(model_name, **cfg.get("model_params", {}))
    N = int(cfg.get("N", 20))
    A, is_exc, pos = make_topology(N, cfg.get("topology", "random"), cfg.get("p", 0.3),
                                   cfg.get("sigma", 0.2), cfg.get("frac_exc", 0.8), seed)
    gain = float(cfg.get("coupling_gain", 1.0))
    W = make_weights(A, is_exc, gain * sim["g_exc"], gain * sim["g_inh"],
                     cfg.get("weight_cv", 0.0), seed)
    alpha, beta, E = model.kinetics(is_exc)
    T = float(cfg.get("T", 5000.0)) + sim["discard"]
    meta = dict(model=model_name, N=N, seed=seed, t_unit_ms=sim["t_unit_ms"],
                E_exc=model.p["E_exc"], E_inh=model.p["E_inh"], syn_delay=sim["syn_delay"],
                spike_pad=model.p["spike_pad"], topology=cfg.get("topology", "random"),
                sim=sim, model_params=model.p)
    Vrec, st, sid, bt, bid = run_network(
        model, W, E, alpha, beta, T, sim["dt"], sim["store_every"], sim["bg_rate"],
        sim["shared_rate"], sim["g_bg"], sim["beta_bg"], model.p["E_exc"], sim["I0"],
        sim["noise_sd"], seed + 1000, model.p["spike_thresh"], model.p["spike_rearm"],
        lambda V: model.release(V), meta)
    dt_store = sim["dt"] * sim["store_every"]
    rec = finish(Vrec, dt_store, st, sid, bt, bid, W, is_exc, pos, meta)
    return rec.crop(sim["discard"], T)          # drop the initial transient (cf. paper Fig. 4A)


def network_stats(rec):
    """Quick regime summary: firing rates and mean pairwise subthreshold correlation."""
    from ..recording import spike_mask
    rates = rec.firing_rates_hz()
    V = rec.V.astype(float).copy()
    m = spike_mask(rec, rec.meta.get("spike_pad", 5.0))
    for i in range(rec.N):                      # crude spike removal for the correlation
        V[m[:, i], i] = np.median(V[~m[:, i], i]) if (~m[:, i]).any() else V[:, i].mean()
    C = np.corrcoef(V.T)
    off = ~np.eye(rec.N, dtype=bool)
    return dict(rate_mean=float(rates.mean()), rate_min=float(rates.min()),
                rate_max=float(rates.max()), corr_mean=float(np.nanmean(C[off])),
                n_links=int(rec.A.sum()))
