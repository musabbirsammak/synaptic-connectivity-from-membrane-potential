#!/usr/bin/env python
"""Hill-Tononi ground truth in NEST, written to the shared Recording format.

Runs in the `sim` environment (Python 3.10, NEST 2.20.x as in the Nieus et al. repo;
NEST 3.x also handled).  Mirrors Nieus et al. (2022), Sec. 2.2:
  * single-compartment `ht_neuron`, default ("cortical excitatory") parameters
  * 80/20 E/I, AMPA (exc) and GABA_A (inh) receptors, 0.1 ms transmission delay
  * all synaptic strengths 4, recovery time constant tau_P = 10 ms (`ht_synapse`)
  * 10 pA bias current, 30 Hz Poisson AMPA background per neuron
  * NEW: V_m of every neuron recorded at 0.1 ms (needed by the physics-informed methods)
The background spike trains are generated here (not by poisson_generator) so that the
exact background event times are known and can be written out as ground-truth events.

Usage
  python sim_nest/nest_ht.py --config configs/data_ht20.yaml --seed 0 --out data/ht20_s0

NOTE: this script could not be executed where it was written (no NEST available there).
Check it on the first run: the receptor names, the dc_generator connection and the
spike-generator rounding are the usual places NEST versions differ.
"""
import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synconn.networks import make_topology  # noqa: E402  (numpy-only modules, safe in `sim`)
from synconn.recording import Recording  # noqa: E402

import nest  # noqa: E402

NEST3 = int(nest.__version__.split(".")[0].replace("nest-", "")) >= 3 if hasattr(nest, "__version__") \
    else False

DEFAULTS = dict(N=20, topology="random", p=0.3, sigma=0.2, frac_exc=0.8, T=5000.0, discard=200.0,
                resolution=0.1, record_dt=0.1, delay=0.1, w_exc=4.0, w_inh=4.0, tau_P=10.0,
                bg_rate_hz=30.0, w_bg=4.0, bias_pA=10.0, use_ht_synapse=True,
                neuron_params={})


def syn_spec(model, weight, delay, receptor, extra):
    key = "synapse_model" if NEST3 else "model"
    d = {key: model, "weight": float(weight), "delay": float(delay), "receptor_type": int(receptor)}
    d.update(extra)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        full = yaml.safe_load(f)
    cfg = dict(DEFAULTS, **full.get("data", full))
    seed, N = args.seed, int(cfg["N"])
    rng = np.random.default_rng(seed + 5000)

    A, is_exc, pos = make_topology(N, cfg["topology"], cfg["p"], cfg["sigma"], cfg["frac_exc"], seed)
    T_total = float(cfg["T"]) + float(cfg["discard"])

    nest.ResetKernel()
    if NEST3:
        nest.SetKernelStatus({"resolution": cfg["resolution"], "rng_seed": seed + 1})
    else:
        nest.SetKernelStatus({"resolution": cfg["resolution"], "grng_seed": seed + 1,
                              "rng_seeds": [seed + 2]})

    neurons = nest.Create("ht_neuron", N)
    if cfg["neuron_params"]:
        nest.SetStatus(neurons, cfg["neuron_params"])
    rt = nest.GetDefaults("ht_neuron")["receptor_types"]
    r_ampa, r_gaba = rt["AMPA"], rt["GABA_A"]

    syn_model, syn_extra = "static_synapse", {}
    if cfg["use_ht_synapse"]:
        syn_model, syn_extra = "ht_synapse", {"tau_P": float(cfg["tau_P"])}

    W = np.zeros((N, N))
    for i, j in zip(*np.nonzero(A)):                       # j -> i
        exc = bool(is_exc[j])
        w = cfg["w_exc"] if exc else cfg["w_inh"]
        W[i, j] = w
        nest.Connect(neurons[j:j + 1], neurons[i:i + 1], "one_to_one",
                     syn_spec(syn_model, w, cfg["delay"], r_ampa if exc else r_gaba, syn_extra))

    # bias current
    if cfg["bias_pA"]:
        dc = nest.Create("dc_generator", 1, {"amplitude": float(cfg["bias_pA"])})
        nest.Connect(dc, neurons, "all_to_all")

    # background: our own Poisson trains, so the event times are known exactly
    res = cfg["resolution"]
    bg_t, bg_id = [], []
    for i in range(N):
        n_ev = rng.poisson(cfg["bg_rate_hz"] * T_total / 1000.0)
        t = np.unique(np.round(rng.uniform(res, T_total - res, n_ev) / res) * res)
        gen = nest.Create("spike_generator", 1, {"spike_times": t.tolist()})
        nest.Connect(gen, neurons[i:i + 1], "one_to_one",
                     syn_spec("static_synapse", cfg["w_bg"], cfg["delay"], r_ampa, {}))
        bg_t.append(t + cfg["delay"])
        bg_id.append(np.full(t.size, i))
    bg_t, bg_id = np.concatenate(bg_t), np.concatenate(bg_id)

    mm_params = {"record_from": ["V_m"], "interval": float(cfg["record_dt"])}
    if not NEST3:
        mm_params["withtime"] = True
    mm = nest.Create("multimeter", 1, mm_params)
    nest.Connect(mm, neurons)
    sd = nest.Create("spike_recorder" if NEST3 else "spike_detector", 1)
    nest.Connect(neurons, sd)

    nest.Simulate(T_total)

    ev = nest.GetStatus(mm, "events")[0]
    gid0 = min(nest.GetStatus(neurons, "global_id")) if NEST3 else min(neurons)
    senders, times, vm = np.asarray(ev["senders"]) - gid0, np.asarray(ev["times"]), np.asarray(ev["V_m"])
    n_samp = int(round(T_total / cfg["record_dt"]))
    V = np.full((n_samp, N), np.nan, np.float32)
    k = np.round(times / cfg["record_dt"]).astype(int) - 1
    ok = (k >= 0) & (k < n_samp)
    V[k[ok], senders[ok]] = vm[ok]
    V = _ffill(V)
    se = nest.GetStatus(sd, "events")[0]
    sp_t, sp_id = np.asarray(se["times"]), np.asarray(se["senders"]) - gid0

    meta = dict(model="ht", N=N, seed=seed, t_unit_ms=1.0, E_exc=0.0, E_inh=-70.0,
                syn_delay=cfg["delay"], spike_pad=5.0, topology=cfg["topology"],
                nest_version=getattr(nest, "__version__", "unknown"), sim=cfg)
    rec = Recording(V, cfg["record_dt"], sp_t, sp_id.astype(int), W, is_exc, pos, meta,
                    bg_t, bg_id.astype(int))
    rec = rec.crop(cfg["discard"], T_total)
    rec.save(args.out, config=full)
    rates = rec.firing_rates_hz()
    print(f"saved {args.out}: N={N}, links={int(A.sum())}, rate={rates.mean():.2f} Hz "
          f"[{rates.min():.2f}, {rates.max():.2f}]")


def _ffill(V):
    for i in range(V.shape[1]):
        col = V[:, i]
        bad = np.isnan(col)
        if bad.all():
            continue
        idx = np.where(~bad, np.arange(col.size), 0)
        np.maximum.accumulate(idx, out=idx)
        col[:] = col[idx]
        first = np.flatnonzero(~bad)[0]
        col[:first] = col[first]
    return V


if __name__ == "__main__":
    main()
