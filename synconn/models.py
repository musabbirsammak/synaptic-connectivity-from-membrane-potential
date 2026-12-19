"""Neuron and synapse models used both to SIMULATE data and 
as the PHYSICS inside the inference methods.  Every function 
takes an array module `xp` (numpy or jax.numpy) so the same equations 
drive the NumPy simulators, the residual regression, and the JAX
differentiable simulator.

Units
  FHN : dimensionless voltage, 1 time unit treated as 1 ms for event binning.
  HH  : mV, ms, uA/cm^2, mS/cm^2, C = 1 uF/cm^2.
"""
from __future__ import annotations

import numpy as np


def sigmoid(x, xp=np):
    return 1.0 / (1.0 + xp.exp(-x))


class FHN:
    name = "fhn"
    n_hidden = 1
    defaults = dict(a=0.7, b=0.8, eps=0.08,
                    E_exc=2.0, E_inh=-2.5,
                    alpha_e=2.0, beta_e=0.1, alpha_i=2.0, beta_i=0.05,
                    theta=1.0, k=0.1,
                    v_rest=-1.1994, w_rest=-0.6243,
                    spike_thresh=1.0, spike_rearm=-0.5, spike_pad=15.0)

    def __init__(self, **kw):
        self.p = dict(self.defaults, **kw)

    def F(self, V, hid, xp=np):
        """Intrinsic dV/dt (no inputs)."""
        return V - V ** 3 / 3 - hid[0]

    def hidden_rhs(self, V, hid, xp=np):
        p = self.p
        return [p["eps"] * (V + p["a"] - p["b"] * hid[0])]

    def hidden_step(self, V, hid, dt, xp=np):
        """Exact update of w for frozen V (w' = eps(V + a - b w) is linear in w)."""
        p = self.p
        w_inf = (V + p["a"]) / p["b"]
        return [w_inf + (hid[0] - w_inf) * xp.exp(-p["eps"] * p["b"] * dt)]

    def hidden_init(self, N, xp=np):
        return [xp.full(N, self.p["w_rest"])]

    def release(self, V, xp=np):
        return sigmoid((V - self.p["theta"]) / self.p["k"], xp)

    def kinetics(self, is_exc):
        p = self.p
        alpha = np.where(is_exc, p["alpha_e"], p["alpha_i"])
        beta = np.where(is_exc, p["beta_e"], p["beta_i"])
        E = np.where(is_exc, p["E_exc"], p["E_inh"])
        return alpha, beta, E

    def init(self, N, rng):
        V = self.p["v_rest"] + 0.05 * rng.normal(size=N)
        return V, self.hidden_init(N)

    def step(self, V, hid, I_ext, dt):
        V_new = V + dt * (self.F(V, hid) + I_ext)
        return V_new, self.hidden_step(V, hid, dt)


def _vtrap(x, y, xp):
    # x / (1 - exp(-x/y)) with the removable singularity at x = 0
    safe = xp.where(xp.abs(x) < 1e-6, 1e-6, x)
    return xp.where(xp.abs(x) < 1e-6, y, safe / (1 - xp.exp(-safe / y)))


class HH:
    name = "hh"
    n_hidden = 3
    defaults = dict(C=1.0, gNa=120.0, gK=36.0, gL=0.3, ENa=50.0, EK=-77.0, EL=-54.387,
                    E_exc=0.0, E_inh=-80.0,
                    # Destexhe-Mainen-Sejnowski kinetic synapses (AMPA, GABA_A), 1/ms
                    alpha_e=1.1, beta_e=0.19, alpha_i=5.0, beta_i=0.18,
                    Vp=2.0, Kp=5.0,
                    v_rest=-65.0,
                    spike_thresh=0.0, spike_rearm=-40.0, spike_pad=5.0)

    def __init__(self, **kw):
        self.p = dict(self.defaults, **kw)

    @staticmethod
    def rates(V, xp=np):
        am = 0.1 * _vtrap(V + 40.0, 10.0, xp)
        bm = 4.0 * xp.exp(-(V + 65.0) / 18.0)
        ah = 0.07 * xp.exp(-(V + 65.0) / 20.0)
        bh = 1.0 / (1.0 + xp.exp(-(V + 35.0) / 10.0))
        an = 0.01 * _vtrap(V + 55.0, 10.0, xp)
        bn = 0.125 * xp.exp(-(V + 65.0) / 80.0)
        return (am, bm), (ah, bh), (an, bn)

    def F(self, V, hid, xp=np):
        p = self.p
        m, h, n = hid
        I_ion = (p["gNa"] * m ** 3 * h * (V - p["ENa"]) + p["gK"] * n ** 4 * (V - p["EK"])
                 + p["gL"] * (V - p["EL"]))
        return -I_ion / p["C"]

    def hidden_rhs(self, V, hid, xp=np):
        out = []
        for x, (a, b) in zip(hid, self.rates(V, xp)):
            out.append(a * (1 - x) - b * x)
        return out

    def hidden_step(self, V, hid, dt, xp=np):
        out = []
        for x, (a, b) in zip(hid, self.rates(V, xp)):
            tot = a + b
            x_inf = a / tot
            out.append(x_inf + (x - x_inf) * xp.exp(-dt * tot))
        return out

    def hidden_init(self, N, xp=np, V=None):
        V = xp.full(N, self.p["v_rest"]) if V is None else V
        return [a / (a + b) for (a, b) in self.rates(V, xp)]

    def release(self, V, xp=np):
        return sigmoid((V - self.p["Vp"]) / self.p["Kp"], xp)

    def kinetics(self, is_exc):
        p = self.p
        alpha = np.where(is_exc, p["alpha_e"], p["alpha_i"])
        beta = np.where(is_exc, p["beta_e"], p["beta_i"])
        E = np.where(is_exc, p["E_exc"], p["E_inh"])
        return alpha, beta, E

    def init(self, N, rng):
        V = self.p["v_rest"] + 0.5 * rng.normal(size=N)
        return V, self.hidden_init(N, V=V)

    def step(self, V, hid, I_ext, dt):
        V_new = V + dt * (self.F(V, hid) + I_ext / self.p["C"])
        return V_new, self.hidden_step(V, hid, dt)


MODELS = {"fhn": FHN, "hh": HH}


def get_model(name, **kw):
    return MODELS[name](**kw)


def reconstruct_hidden(model, V, dt):
    """Integrate the hidden-variable ODEs driven by the OBSERVED voltage.
    V: (n, N).  Returns list of arrays (n, N), one per hidden variable."""
    n, N = V.shape
    hid = model.hidden_init(N) if model.name == "fhn" else model.hidden_init(N, V=V[0].astype(float))
    out = [np.empty((n, N)) for _ in hid]
    for t in range(n):
        for o, x in zip(out, hid):
            o[t] = x
        hid = model.hidden_step(V[t].astype(float), hid, dt)
    return out


def reconstruct_gates(model, V, dt, alpha, beta, s0=0.0):
    """Synaptic gates s_j(t) from the observed presynaptic voltages (n, N).
    alpha, beta: arrays (N,) of rise/decay rates for each presynaptic neuron."""
    n, N = V.shape
    s = np.full(N, s0, float)
    out = np.empty((n, N))
    for t in range(n):
        out[t] = s
        r = alpha * model.release(V[t].astype(float))
        tot = r + beta
        s_inf = r / tot
        s = s_inf + (s - s_inf) * np.exp(-tot * dt)
    return out


def exp_kernel_gates(spike_t, spike_id, N, n, dt, tau):
    """Model-agnostic alternative: s_j = sum over spikes of exp(-(t - t_k)/tau)."""
    s = np.zeros((n, N))
    k = np.clip(np.ceil(spike_t / dt).astype(int), 0, n - 1)
    np.add.at(s, (k, spike_id), 1.0)
    decay = np.exp(-dt / tau)
    for t in range(1, n):
        s[t] += s[t - 1] * decay
    return s
