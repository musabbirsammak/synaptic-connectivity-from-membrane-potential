"""Bring a recording into the units of the inference model.

Matched physics (FHN data -> FHN model, HH -> HH): identity.
Mismatched (HH or Hill-Tononi data in mV -> FHN model): per-neuron affine map
    v = (V - beta_i) / alpha_i
that sends the neuron's resting level to the FHN rest and its spike peak to the FHN peak,
plus a global time rescaling t' = t / tau_hat.  Reversal potentials given in data units
(meta E_exc, E_inh) are mapped with the same affine transform, so the sign structure
(Dale's principle through E_j) is preserved.  HH model on HT data: both in mV, no map.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import get_model
from .recording import spike_mask

FHN_REST, FHN_PEAK = -1.2, 1.9


@dataclass
class Obs:
    V: np.ndarray          # (n, N) in model units
    dt: float              # model time units per sample
    mask: np.ndarray       # (n, N) True near spikes of that neuron
    E: np.ndarray          # (N,) reversal potential of each PRESYNAPTIC neuron (model units)
    E_exc_i: np.ndarray    # (N,) excitatory reversal seen by each POSTSYNAPTIC neuron
    E_inh_i: np.ndarray
    is_exc: np.ndarray
    spike_t: np.ndarray    # model time units
    spike_id: np.ndarray
    model: object
    info: dict


def to_model_units(rec, model_name, model_params=None, time_scale=None, spike_pad=None, smooth=0.0):
    """smooth: Savitzky-Golay window (data time units, polyorder 3) applied to V before
    anything is differentiated -- the main defence against measurement noise."""
    model = get_model(model_name, **(model_params or {}))
    data_model = rec.meta.get("model", model_name)
    V = rec.V.astype(float)
    if smooth and smooth > 0:
        from scipy.signal import savgol_filter
        w = int(round(smooth / rec.dt)) | 1
        if w >= 5:
            V = savgol_filter(V, w, 3, axis=0)
    N = rec.N
    pad = spike_pad if spike_pad is not None else rec.meta.get("spike_pad", model.p["spike_pad"])
    mask = spike_mask(rec, pad)
    info = dict(data_model=data_model, inference_model=model_name)
    if data_model == model_name:
        tau = 1.0 if time_scale is None else float(time_scale)
        E_exc = np.full(N, model.p["E_exc"])
        E_inh = np.full(N, model.p["E_inh"])
        Vm = V
    elif model_name == "fhn":
        rest = np.array([np.median(V[~mask[:, i], i]) if (~mask[:, i]).any() else np.median(V[:, i])
                         for i in range(N)])
        peak = np.percentile(V, 99.9, axis=0)
        alpha = np.maximum(peak - rest, 1e-3) / (FHN_PEAK - FHN_REST)
        beta = rest - alpha * FHN_REST
        Vm = (V - beta) / alpha
        E_exc = (rec.meta.get("E_exc", 0.0) - beta) / alpha       # per postsynaptic neuron
        E_inh = (rec.meta.get("E_inh", -75.0) - beta) / alpha
        tau = 10.0 if time_scale is None else float(time_scale)   # ms per FHN time unit
        info.update(alpha=alpha.tolist(), beta=beta.tolist())
    elif model_name == "hh":
        tau = 1.0 if time_scale is None else float(time_scale)
        E_exc = np.full(N, rec.meta.get("E_exc", model.p["E_exc"]))
        E_inh = np.full(N, rec.meta.get("E_inh", model.p["E_inh"]))
        Vm = V
    else:
        raise ValueError(model_name)
    info["time_scale"] = tau
    E_pre = np.where(rec.is_exc, E_exc.mean(), E_inh.mean())
    return Obs(Vm, rec.dt / tau, mask, E_pre, np.broadcast_to(E_exc, (N,)).astype(float),
               np.broadcast_to(E_inh, (N,)).astype(float), rec.is_exc.copy(),
               rec.spike_t / tau, rec.spike_id, model, info)
