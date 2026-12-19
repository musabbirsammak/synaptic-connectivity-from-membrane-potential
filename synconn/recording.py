"""The on-disk data format shared by every simulator and every inference method.

data/<run_id>/
    V.npy         float32 (n_samples, N)  membrane potential, model units (mV for HH/HT)
    spikes.npz    times (float), ids (int)          spike times in time units
    bg.npz        times, ids                         background (Poisson) synaptic events
    W_true.npy    float (N, N)  W[i, j] = conductance j -> i
    is_exc.npy    bool  (N,)
    pos.npy       float (N, 2)
    meta.json     dt, t_unit_ms, model, E_exc, E_inh, syn_delay, ...
    config.yaml   the simulation config that produced the run

The simulator environment (NEST 2.20) and the inference environment (JAX) only meet
through these files.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import yaml


@dataclass
class Recording:
    V: np.ndarray                 # (n_samples, N)
    dt: float                     # sampling step of V, in model time units
    spike_t: np.ndarray           # spike times
    spike_id: np.ndarray          # neuron index of each spike
    W_true: np.ndarray
    is_exc: np.ndarray
    pos: np.ndarray
    meta: dict = field(default_factory=dict)
    bg_t: np.ndarray = None       # background event times
    bg_id: np.ndarray = None

    # ------------------------------------------------------------------ basics
    @property
    def N(self):
        return self.V.shape[1]

    @property
    def T(self):
        return self.V.shape[0] * self.dt

    @property
    def A(self):
        return self.W_true > 0

    @property
    def t_unit_ms(self):
        return float(self.meta.get("t_unit_ms", 1.0))

    def spike_trains(self):
        return [np.sort(self.spike_t[self.spike_id == j]) for j in range(self.N)]

    def firing_rates_hz(self):
        T_s = self.T * self.t_unit_ms / 1000.0
        return np.bincount(self.spike_id, minlength=self.N) / T_s

    # ------------------------------------------------------------- transforms
    def crop(self, t0, t1):
        """Keep [t0, t1) in time units; spikes and events are re-referenced to t0."""
        i0, i1 = int(round(t0 / self.dt)), int(round(t1 / self.dt))
        keep = (self.spike_t >= t0) & (self.spike_t < t1)
        r = Recording(self.V[i0:i1].copy(), self.dt, self.spike_t[keep] - t0, self.spike_id[keep],
                      self.W_true, self.is_exc, self.pos, dict(self.meta))
        if self.bg_t is not None:
            kb = (self.bg_t >= t0) & (self.bg_t < t1)
            r.bg_t, r.bg_id = self.bg_t[kb] - t0, self.bg_id[kb]
        return r

    def subset(self, idx):
        """Observe only neurons idx (sub-sampling). Hidden neurons disappear entirely."""
        idx = np.asarray(idx)
        remap = -np.ones(self.N, int)
        remap[idx] = np.arange(len(idx))
        ks = np.isin(self.spike_id, idx)
        r = Recording(self.V[:, idx].copy(), self.dt, self.spike_t[ks], remap[self.spike_id[ks]],
                      self.W_true[np.ix_(idx, idx)], self.is_exc[idx], self.pos[idx], dict(self.meta))
        if self.bg_t is not None:
            kb = np.isin(self.bg_id, idx)
            r.bg_t, r.bg_id = self.bg_t[kb], remap[self.bg_id[kb]]
        r.meta["observed_idx"] = idx.tolist()
        return r

    def with_voltage_noise(self, sd, seed=0, relative=True):
        """Additive white measurement noise. relative=True: sd is a fraction of each
        neuron's subthreshold voltage SD (robust to model units)."""
        if sd <= 0:
            return self
        rng = np.random.default_rng(seed)
        scale = sd * subthreshold_sd(self) if relative else np.full(self.N, sd)
        r = Recording(self.V + (rng.normal(size=self.V.shape) * scale[None, :]).astype(self.V.dtype),
                      self.dt, self.spike_t, self.spike_id, self.W_true, self.is_exc, self.pos,
                      dict(self.meta), self.bg_t, self.bg_id)
        return r

    # --------------------------------------------------------------------- io
    def save(self, path, config=None):
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "V.npy"), self.V.astype(np.float32))
        np.savez(os.path.join(path, "spikes.npz"), times=self.spike_t, ids=self.spike_id)
        if self.bg_t is not None:
            np.savez(os.path.join(path, "bg.npz"), times=self.bg_t, ids=self.bg_id)
        np.save(os.path.join(path, "W_true.npy"), self.W_true)
        np.save(os.path.join(path, "is_exc.npy"), self.is_exc)
        np.save(os.path.join(path, "pos.npy"), self.pos)
        meta = {k: v for k, v in self.meta.items() if not k.startswith("_")}
        meta["dt"] = self.dt
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=_jsonable)
        if config is not None:
            with open(os.path.join(path, "config.yaml"), "w") as f:
                yaml.safe_dump(config, f, sort_keys=False)

    @staticmethod
    def load(path, mmap=False):
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        sp = np.load(os.path.join(path, "spikes.npz"))
        r = Recording(np.load(os.path.join(path, "V.npy"), mmap_mode="r" if mmap else None),
                      float(meta["dt"]), sp["times"], sp["ids"].astype(int),
                      np.load(os.path.join(path, "W_true.npy")),
                      np.load(os.path.join(path, "is_exc.npy")).astype(bool),
                      np.load(os.path.join(path, "pos.npy")), meta)
        bgp = os.path.join(path, "bg.npz")
        if os.path.exists(bgp):
            bg = np.load(bgp)
            r.bg_t, r.bg_id = bg["times"], bg["ids"].astype(int)
        return r


def subthreshold_sd(rec, pad=None):
    """Per-neuron SD of V with samples near spikes removed."""
    mask = spike_mask(rec, pad if pad is not None else rec.meta.get("spike_pad", 5.0))
    out = np.empty(rec.N)
    for i in range(rec.N):
        v = rec.V[~mask[:, i], i]
        out[i] = v.std() if v.size > 10 else rec.V[:, i].std()
    return out


def spike_mask(rec, pad):
    """Boolean (n_samples, N): True within [-pad/4, +pad] time units of a spike of that neuron."""
    n = rec.V.shape[0]
    m = np.zeros((n, rec.N), bool)
    lo, hi = int(np.ceil(0.25 * pad / rec.dt)), int(np.ceil(pad / rec.dt))
    k = np.round(rec.spike_t / rec.dt).astype(int)
    for kk, j in zip(k, rec.spike_id):
        m[max(kk - lo, 0):min(kk + hi + 1, n), j] = True
    return m


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
