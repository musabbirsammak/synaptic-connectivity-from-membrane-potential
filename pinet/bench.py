"""Benchmark runner: networks x conditions x repetitions x methods.

One job = (network seed, condition, repetition).  Each job writes one JSON file
results/<exp>/rows/<job_id>.json, so runs are resumable and trivially parallel
(--jobs for local processes, --shard k/n for SLURM job arrays).

Config keys (see configs/*.yaml):
  name, out
  data:      simulation / loading settings (model fhn|hh|ht, N, topology, p, T, sim:{...})
  networks:  list of network seeds (the experimental unit)
  reps:      noise repetitions per network (averaged within network in the analysis)
  factors:   {factor: [levels]}  full grid.  Recognised factors:
               record_length   crop length (model time units)
               obs_noise       voltage noise SD as a fraction of subthreshold SD
               event_noise     [k_exc, k_inh] instrumental noise for MCLRL (x 30 Hz)
               misclass        fraction of IPSPs relabelled EPSPs (MCLRL)
               observed_frac   fraction of neurons observed
               subsample_mode  random | less | most (connected neurons, paper Fig. 5D)
               data.<key>      any data-level setting (forces a new simulation),
                               e.g. data.coupling_gain, data.sim.shared_rate, data.weight_cv
  fixed:     default value of every factor not in the grid
  methods:   {label: {type: mclrl|residual|diffsim|pinn, select: [...], ...kwargs}}
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import time
import traceback

import numpy as np
import yaml

from .eval import select as S
from .eval.bias import fpr_by_correlation, voltage_correlation
from .eval.metrics import (partial_auc, roc_from_scores, score_links, score_path,
                           summarize_path)
from .recording import Recording
from .sim.events import (add_instrumental_noise, auto_lags, detect_events_deconv,
                         detect_events_from_voltage, detect_events_template, detection_quality,
                         ground_truth_events, misclassify_ipsps, widen_lags)

FIXED_DEFAULTS = dict(record_length=None, obs_noise=0.0, event_noise=[0, 0], misclass=0.0,
                      observed_frac=1.0, subsample_mode="random")


# ----------------------------------------------------------------------- data
def _set(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def data_config(cfg, cond):
    dc = copy.deepcopy(cfg["data"])
    for k, v in cond.items():
        if k.startswith("data."):
            _set(dc, k[5:], v)
    return dc


def data_key(dc):
    return hashlib.sha1(json.dumps(dc, sort_keys=True, default=str).encode()).hexdigest()[:10]


def get_recording(dc, seed, cache_dir="data"):
    if dc.get("model") == "ht" or dc.get("source") == "dir":
        path = dc["dir_pattern"].format(seed=seed)
        if not os.path.exists(os.path.join(path, "V.npy")):
            raise FileNotFoundError(f"{path}: run sim_nest/nest_ht.py in the `sim` env first")
        return Recording.load(path)
    from .sim.simulate import simulate
    path = os.path.join(cache_dir, f"{dc.get('model', 'fhn')}_{data_key(dc)}_s{seed}")
    if os.path.exists(os.path.join(path, "V.npy")):
        return Recording.load(path)
    rec = simulate(dc, seed=seed)
    rec.save(path, config=dc)
    return rec


def apply_condition(rec, cond, seed):
    """Returns the observed recording; .meta['_full'] keeps the cropped full network so
    that ground-truth events include PSPs caused by HIDDEN presynaptic neurons."""
    rng = np.random.default_rng(seed)
    if cond.get("record_length"):
        rec = rec.crop(0.0, min(float(cond["record_length"]), rec.T))
    full = rec
    frac = float(cond.get("observed_frac", 1.0))
    if frac < 1.0:
        n_obs = max(int(round(frac * rec.N)), 2)
        mode = cond.get("subsample_mode", "random")
        if mode == "random":
            idx = np.sort(rng.choice(rec.N, n_obs, replace=False))
        else:
            deg = rec.A.sum(0) + rec.A.sum(1)
            o = np.argsort(deg + 1e-6 * rng.random(rec.N))
            idx = np.sort(o[:n_obs] if mode == "less" else o[-n_obs:])
        rec = rec.subset(idx)
    if cond.get("obs_noise", 0.0):
        rec = rec.with_voltage_noise(float(cond["obs_noise"]), seed=seed + 17)
    rec.meta["_full"] = full
    return rec


def make_events(rec, cond, mcfg, seed):
    """MCLRL input.  events = ground_truth (paper protocol: simulator events, includes PSPs
    from hidden neurons) | template (Clements-Bekkers, self-calibrated; the default
    realistic detector, alias 'detected') | deconv (Pernia-Andrade) | derivative (simple
    slope threshold).  lags = 1 (paper) | [lo, hi] | 'auto' (blind, from the pooled
    spike-to-onset cross-correlogram; default for detected events)."""
    kind = mcfg.get("events", "ground_truth")
    bin_ms = mcfg.get("bin_ms", 1.0)
    full = rec.meta.get("_full", rec)
    idx = rec.meta.get("observed_idx")
    truth = ground_truth_events(full, bin_ms)
    if idx is not None:                 # observed neurons only; hidden inputs stay as events
        truth = dict(truth, X=truth["X"][:, idx], Y=truth["Y"][:, idx])
    det_kw = mcfg.get("detector", {})
    if kind == "ground_truth":
        ev = truth
    elif kind in ("template", "detected"):
        ev = detect_events_template(rec, bin_ms, **det_kw)
    elif kind == "deconv":
        ev = detect_events_deconv(rec, bin_ms, **det_kw)
    elif kind == "derivative":
        ev = detect_events_from_voltage(rec, bin_ms, mcfg.get("k_mad", 4.0))
    else:
        raise ValueError(kind)
    info = {}
    if kind != "ground_truth":
        info["detection"] = detection_quality(ev, truth)
        if "template" in ev:
            info["template"] = {k: float(v) for k, v in ev["template"].items()}
    ke, ki = cond.get("event_noise", [0, 0])
    if ke or ki:
        ev = add_instrumental_noise(ev, ke, ki, seed=seed + 31)
    if cond.get("misclass", 0.0):
        ev = misclassify_ipsps(ev, cond["misclass"], seed=seed + 37)
    lags = mcfg.get("lags", 1 if kind == "ground_truth" else "auto")
    if lags == "auto":
        lags = auto_lags(ev)
    if lags not in (1, (1, 1), [1, 1]):
        ev = widen_lags(ev, tuple(lags) if not np.isscalar(lags) else lags)
    info["lags"] = list(lags) if not np.isscalar(lags) else [1, int(lags)]
    ev["_info"] = info
    return ev


# --------------------------------------------------------------------- methods
def run_method(rec, cond, mcfg, seed):
    kind = mcfg["type"]
    kw = {k: v for k, v in mcfg.items() if k not in ("type", "select", "events", "bin_ms", "k_mad",
                                                         "stability", "warm_start", "detector", "lags")}
    if kind == "mclrl":
        ev = make_events(rec, cond, mcfg, seed)
        from .methods import mclrl
        kw.setdefault("heldout_frac", 0.2)
        p = mclrl.fit(ev, **kw)
        p.extra.update(ev.get("_info", {}))
        return p, dict(ev=ev)
    if kind == "residual":
        from .methods import residual
        kw.setdefault("heldout_frac", 0.2)
        if "auto" in (kw.get("time_scale"), kw.get("kernel_tau_ms")):
            return residual.fit_auto(rec, **kw), {}
        return residual.fit(rec, **kw), {}
    if kind in ("diffsim", "pinn") and kw.get("time_scale") == "auto":
        from .methods import residual
        rp = residual.fit_auto(rec, model=kw.get("model", "fhn"), time_scale="auto", nuisance="greybox")
        kw["time_scale"] = rp.extra["auto"]["time_scale"]
    if kind == "diffsim":
        from .methods import diffsim
        if mcfg.get("warm_start"):
            from .methods import residual
            r = residual.fit(rec, model=kw.get("model", "fhn"), heldout_frac=0.2)
            g = S.by_gap(r)
            kw["init_W"] = (r.SE[g["idx"]] + r.SI[g["idx"]])
        return diffsim.fit(rec, seed=seed, **kw), {}
    if kind == "pinn":
        from .methods import pinn
        return pinn.fit(rec, seed=seed, **kw), {}
    raise ValueError(kind)


def apply_selection(path, rec, rules, mcfg, ctx, seed):
    out = {}
    for rule in rules:
        try:
            if rule == "dale":
                raw = path.extra.get("raw_EI")
                r = S.by_dale(path, rec.is_exc, *(raw if raw is not None else (None, None)))
            elif rule == "heldout":
                r = S.by_heldout(path, 0.0)
            elif rule.startswith("heldout"):
                r = S.by_heldout(path, float(rule.split(":")[1]))
            elif rule == "bic":
                r = S.by_bic(path)
            elif rule == "gap":
                r = S.by_gap(path, raw=path.extra.get("raw_EI"))
            elif rule == "stability":
                r = _stability(path, rec, mcfg, ctx, seed)
            else:
                raise ValueError(rule)
        except Exception as e:  # a failing rule must not kill the job
            out[rule] = dict(error=repr(e))
            continue
        if r is None:
            continue
        pe, pi = r["links"]
        sc = score_links(rec.A, rec.is_exc, pe, pi)
        sc["lambda"] = r.get("lambda_")
        out[rule] = sc
        out[rule]["_links"] = (pe | pi)
    return out


def _stability(path, rec, mcfg, ctx, seed):
    st = mcfg.get("stability", {})
    lam = path.lambdas
    if mcfg["type"] == "residual":
        from .methods import residual
        from .methods.residual import build_design
        from .preprocess import to_model_units
        kw = {k: v for k, v in mcfg.items() if k in ("model", "model_params", "labels", "drive",
                                                     "nuisance", "time_scale", "kernel_tau_ms", "smooth")}
        obs = to_model_units(rec, kw.get("model", "fhn"), kw.get("model_params"), kw.get("time_scale"),
                             smooth=kw.get("smooth", 1.0))
        des = build_design(obs, kw.get("drive", "kinetic"), kw.get("labels", "known"), kw.get("kernel_tau_ms"))
        kw.pop("smooth", None)
        fit_fn = lambda keep: residual.fit(rec, alphas=lam, obs=obs, des=des, time_keep=keep, **kw)
        n_time, block = rec.V.shape[0] - 1, int(round(st.get("block", 100.0) / rec.dt))
    elif mcfg["type"] == "mclrl":
        from .methods import mclrl
        ev = ctx["ev"]
        fit_fn = lambda keep: mclrl.fit(ev, lambdas=lam, time_keep=keep, max_iter=200)
        n_time, block = ev["X"].shape[0], int(round(st.get("block", 100.0)))
    else:
        raise ValueError("stability selection implemented for residual and mclrl")
    return S.stability(fit_fn, n_time, block, B=st.get("B", 20), pi_thr=st.get("pi_thr", 0.8),
                       q_frac=st.get("q_frac", 0.3), seed=seed)


# ------------------------------------------------------------------------ jobs
def conditions(cfg):
    fixed = dict(FIXED_DEFAULTS, **cfg.get("fixed", {}))
    factors = cfg.get("factors", {})
    keys = list(factors)
    for combo in itertools.product(*[factors[k] for k in keys]) if keys else [()]:
        c = dict(fixed)
        c.update(dict(zip(keys, combo)))
        yield c


def job_list(cfg):
    jobs = []
    for net in cfg.get("networks", [0]):
        for ci, cond in enumerate(conditions(cfg)):
            for rep in range(int(cfg.get("reps", 1))):
                jid = f"n{net}_c{ci}_r{rep}"
                jobs.append(dict(job_id=jid, network=net, cond_idx=ci, cond=cond, rep=rep))
    return jobs


def run_job(cfg, job, out_dir, cache_dir="data", save_paths=True, methods=None, retry_errors=True):
    """Run every method of the config that this job has not finished yet.  An existing
    result file is extended, never recomputed: adding a method to a config and rerunning
    only fits the new method (and, by default, methods that previously crashed)."""
    fn = os.path.join(out_dir, "rows", f"{job['job_id']}.json")
    wanted = [m for m in cfg["methods"] if not methods or m in methods]
    old = None
    if os.path.exists(fn):
        with open(fn) as f:
            old = json.load(f)
        done = {m for m, r in old.get("methods", {}).items() if not (retry_errors and "error" in r)}
        wanted = [m for m in wanted if m not in done]
        if not wanted:
            return "skip"
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    cond = job["cond"]
    seed = 1000 * job["network"] + 100 * job["cond_idx"] + job["rep"]
    t0 = time.time()
    dc = data_config(cfg, cond)
    rec_full = get_recording(dc, job["network"], cache_dir)
    rec = apply_condition(rec_full, cond, seed)
    C = voltage_correlation(rec)
    result = dict(job, exp=cfg["name"], data_key=data_key(dc), N_obs=rec.N,
                  n_links=int(rec.A.sum()), rate_hz=float(rec.firing_rates_hz().mean()),
                  corr_mean=float(np.mean(np.abs(C[~np.eye(rec.N, dtype=bool)]))), methods={})
    if old is not None:
        result["methods"] = dict(old.get("methods", {}))
    for label, mcfg in cfg["methods"].items():
        if label not in wanted:
            continue
        try:
            path, ctx = run_method(rec, cond, mcfg, seed)
            rows = score_path(path, rec.A, rec.is_exc, rec.W_true)
            summ = summarize_path(rows)
            fpr, tpr = roc_from_scores(rec.A, path.entry_scores())
            sel = apply_selection(path, rec, mcfg.get("select", ["gap"]), mcfg, ctx, seed)
            bias = {}
            for rule, sc in sel.items():
                if "_links" in sc:
                    bias[rule] = fpr_by_correlation(rec.A, sc.pop("_links"), C)
            k = summ["oracle_idx"]
            pe, pi, pa = path.links(k)
            bias["oracle"] = fpr_by_correlation(rec.A, pa, C)
            result["methods"][label] = dict(
                type=mcfg["type"], runtime_s=path.runtime_s, oracle=summ,
                oracle_row={kk: v for kk, v in rows[k].items()}, select=sel,
                pauc=partial_auc(fpr, tpr, 0.1), curve=dict(
                    lam=[r["lambda"] for r in rows], mcc_all=[r["mcc_all"] for r in rows],
                    mcc_exc=[r["mcc_exc"] for r in rows], mcc_inh=[r["mcc_inh"] for r in rows],
                    tpr=[r["tpr_all"] for r in rows], fpr=[r["fpr_all"] for r in rows]),
                bias=bias, **{k: path.extra[k] for k in ("detection", "template", "lags", "auto")
                              if k in path.extra})
            if save_paths:
                os.makedirs(os.path.join(out_dir, "paths"), exist_ok=True)
                path.save(os.path.join(out_dir, "paths", f"{job['job_id']}_{label}.npz"))
        except Exception as e:
            result["methods"][label] = dict(type=mcfg["type"], error=repr(e),
                                            traceback=traceback.format_exc())
    result["wall_s"] = time.time() - t0 + (old.get("wall_s", 0.0) if old else 0.0)
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:                       # write-then-rename: never a half file
        json.dump(result, f, default=_json_default)
    os.replace(tmp, fn)
    return "done" if old is None else f"added {','.join(wanted)}"


def _json_default(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("out", os.path.join("results", cfg["name"]))
    return cfg
