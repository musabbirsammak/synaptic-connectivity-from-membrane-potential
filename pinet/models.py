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

