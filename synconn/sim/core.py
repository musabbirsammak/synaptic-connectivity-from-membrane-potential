"""Shared machinery for the in-house network simulators (FHN and HH).

Every simulator integrates

    C dV_i/dt = F(V_i, hidden_i) + sum_j W_ij s_j (E_j - V_i) + g_bg b_i (E_exc - V_i) + I0 + noise

where s_j is a kinetic synaptic gate driven by the presynaptic voltage
    ds_j/dt = alpha_j * T(V_j) * (1 - s_j) - beta_j * s_j
and b_i is a background AMPA-like conductance that jumps by 1 at Poisson events
(rate bg_rate, plus optional shared events at shared_rate that hit every neuron at once)
and decays with rate beta_bg.  The Poisson background mirrors the 30 Hz input of
Nieus et al. (2022); the shared component is the knob for correlated / synchronous regimes.
"""
from __future__ import annotations

import numpy as np

from ..recording import Recording


class SpikeDetector:
    """Upward threshold crossing with hysteresis (arm below `rearm`)."""

    def __init__(self, N, thresh, rearm):
        self.thresh, self.rearm = thresh, rearm
        self.armed = np.ones(N, bool)
        self.t, self.ids = [], []

    def step(self, v_old, v_new, t_old, dt):
        fire = self.armed & (v_new >= self.thresh) & (v_old < self.thresh)
        if fire.any():
            j = np.flatnonzero(fire)
            frac = (self.thresh - v_old[j]) / np.maximum(v_new[j] - v_old[j], 1e-12)
            self.t.extend((t_old + frac * dt).tolist())
            self.ids.extend(j.tolist())
            self.armed[j] = False
        self.armed |= v_new < self.rearm

    def result(self):
        t, ids = np.array(self.t), np.array(self.ids, int)
        o = np.argsort(t, kind="stable")
        return t[o], ids[o]


def poisson_background(N, n_steps, dt, rate, shared_rate, rng):
    """Boolean event matrix (n_steps, N) and the event list (times, ids)."""
    ev = rng.random((n_steps, N)) < rate * dt
    if shared_rate > 0:
        ev |= (rng.random(n_steps) < shared_rate * dt)[:, None]
    k, ids = np.nonzero(ev)
    return ev, (k + 0.5) * dt, ids


def run_network(neuron, W, E_rev, alpha, beta, T, dt, store_every, bg_rate, shared_rate,
                g_bg, beta_bg, E_bg, I0, noise_sd, seed, spike_thresh, spike_rearm,
                release, meta):
    """Generic Euler / exponential-Euler loop.  `neuron` supplies init/step for V+hidden."""
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    n_steps = int(round(T / dt))
    ev, bg_t, bg_id = poisson_background(N, n_steps, dt, bg_rate, shared_rate, rng)
    V, hid = neuron.init(N, rng)
    s = np.zeros(N)
    b = np.zeros(N)
    I0 = np.broadcast_to(np.asarray(I0, float), (N,)).copy()
    sE = E_rev
    n_store = n_steps // store_every
    Vrec = np.empty((n_store, N), np.float32)
    det = SpikeDetector(N, spike_thresh, spike_rearm)
    noise_scale = noise_sd * np.sqrt(dt)
    decay_bg = np.exp(-beta_bg * dt)
    for k in range(n_steps):
        g_syn = W @ s                       # total synaptic conductance onto each i
        I_syn = W @ (s * sE) - V * g_syn    # sum_j W_ij s_j (E_j - V_i)
        I_ext = I_syn + g_bg * b * (E_bg - V) + I0
        V_new, hid = neuron.step(V, hid, I_ext, dt)
        if noise_sd > 0:
            V_new = V_new + noise_scale * rng.normal(size=N)
        # synaptic gates: exact update for fixed presynaptic voltage
        r = alpha * release(V)
        tot = r + beta
        s_inf = np.where(tot > 0, r / np.maximum(tot, 1e-12), 0.0)
        s = s_inf + (s - s_inf) * np.exp(-tot * dt)
        b = b * decay_bg + ev[k]
        det.step(V, V_new, k * dt, dt)
        V = V_new
        if (k + 1) % store_every == 0:
            Vrec[(k + 1) // store_every - 1] = V
    spike_t, spike_id = det.result()
    return Vrec, spike_t, spike_id, bg_t, bg_id


def finish(Vrec, dt_store, spike_t, spike_id, bg_t, bg_id, W, is_exc, pos, meta):
    return Recording(Vrec, dt_store, spike_t, spike_id, W, is_exc, pos, meta, bg_t, bg_id)
