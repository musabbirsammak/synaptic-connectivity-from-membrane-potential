"""Physics-informed residual regression (equation-error estimator).

    r_i(t) = dV_i/dt - F(V_i, h_i)  =  sum_j W_ij s_j(t) (E_j - V_i(t))  +  nuisance  +  noise

* h_i (hidden intrinsic variables: FHN w, or HH m,h,n) and s_j (synaptic gates) are
  reconstructed by integrating their ODEs driven by the OBSERVED voltages.
* The model is linear in W, so each row of W is a non-negative lasso.
* Nuisance regressors are unpenalised and projected out first (Frisch-Waugh-Lovell):
    'none'      : nothing
    'intercept' : constant (absorbs bias current and mean background drive)
    'greybox'   : 1, V, V^2, V^3, h, F  -- lets the fit rescale / correct a mismatched
                  intrinsic model instead of blaming the mismatch on fake synapses
* labels = 'known'    : E_j from the known type of neuron j (one column per j)
           'inferred' : two columns per j (excitatory-like and inhibitory-like drive),
                        then Dale assignment: each j gets the type with the larger total
                        weight and the other column is zeroed.  This turns sign
                        recovery into a measurable outcome.
* drive = 'kinetic' : gates from the model's release(V) kinetics
          'kernel'  : exponential kernels on detected spike times (model-agnostic)
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import lasso_path

from ..models import reconstruct_gates, reconstruct_hidden, exp_kernel_gates
from ..preprocess import to_model_units
from .base import Path


def build_design(obs, drive="kinetic", labels="known", kernel_tau_ms=None):
    """Return dict with target residual R (n-1, N), gate arrays, hidden states."""
    model = obs.model
    V = obs.V
    n, N = V.shape
    hid = reconstruct_hidden(model, V, obs.dt)
    F = model.F(V, hid)
    R = (V[1:] - V[:-1]) / obs.dt - F[:-1]
    gates = {}
    if drive == "kinetic":
        for typ in ((True, False) if labels == "inferred" else ("known",)):
            ie = obs.is_exc if typ == "known" else np.full(N, typ)
            a, b, _ = model.kinetics(ie)
            gates[typ] = reconstruct_gates(model, V, obs.dt, a, b)
    elif drive == "kernel":
        for typ in ((True, False) if labels == "inferred" else ("known",)):
            ie = obs.is_exc if typ == "known" else np.full(N, typ)
            _, b, _ = model.kinetics(ie)
            # kernel time constant is given in data milliseconds; default: model decay rate
            tau = (kernel_tau_ms / obs.info["time_scale"]) if kernel_tau_ms is not None \
                else float(1.0 / np.mean(b))
            gates[typ] = exp_kernel_gates(obs.spike_t, obs.spike_id, N, n, obs.dt, tau)
    else:
        raise ValueError(drive)
    return dict(R=R, hid=[h[:-1] for h in hid], F=F[:-1], V=V[:-1], gates=gates)


def _columns(obs, des, i, labels):
    V_i = des["V"][:, i]
    if labels == "known":
        s = des["gates"]["known"][:-1]
        E = np.where(obs.is_exc, obs.E_exc_i[i], obs.E_inh_i[i])
        X = s * (E[None, :] - V_i[:, None])
        X[:, i] = 0.0
        return X
    sE, sI = des["gates"][True][:-1], des["gates"][False][:-1]
    XE = sE * (obs.E_exc_i[i] - V_i)[:, None]
    XI = sI * (obs.E_inh_i[i] - V_i)[:, None]
    XE[:, i] = 0.0
    XI[:, i] = 0.0
    return np.hstack([XE, XI])


def _nuisance(des, i, kind):
    n = des["R"].shape[0]
    if kind == "none":
        return None
    cols = [np.ones(n)]
    if kind == "greybox":
        v = des["V"][:, i]
        cols += [v, v ** 2, v ** 3, des["F"][:, i]] + [h[:, i] for h in des["hid"]]
    return np.column_stack(cols)


def _project(M, X, y):
    """Remove the span of M from X and y (unpenalised nuisance)."""
    if M is None:
        return X, y, None
    Q, _ = np.linalg.qr(M)
    return X - Q @ (Q.T @ X), y - Q @ (Q.T @ y), Q


def fit(rec, model="fhn", model_params=None, labels="known", drive="kinetic", nuisance="intercept",
        alphas=None, n_lambdas=20, lambda_hi=0.3, lambda_ratio=1e-3, stride=1, use_spikes=False,
        heldout_frac=0.0, time_scale=None, kernel_tau_ms=None, dale_assign=True, standardize=True,
        obs=None, des=None, time_keep=None, smooth=1.0):
    """Fit the regularisation path.  Lambda is in standardised units (each column and each
    target scaled to unit SD), so one global grid is meaningful for every neuron."""
    t0 = time.time()
    if obs is None:
        obs = to_model_units(rec, model, model_params, time_scale, smooth=smooth)
    if des is None:
        des = build_design(obs, drive, labels, kernel_tau_ms)
    N = obs.V.shape[1]
    n = des["R"].shape[0]
    if alphas is None:
        alphas = lambda_hi * np.logspace(0, np.log10(lambda_ratio), n_lambdas)
    alphas = np.sort(np.asarray(alphas, float))[::-1]
    L = len(alphas)
    K = N if labels == "known" else 2 * N
    Wpath = np.zeros((L, N, K))
    rss = np.zeros((L, N))
    nobs = np.zeros(N)
    held = np.zeros(L) if heldout_frac > 0 else None
    n_train = int(round(n * (1 - heldout_frac)))
    for i in range(N):
        keep = np.ones(n, bool) if use_spikes else ~obs.mask[:-1, i]
        if time_keep is not None:                    # used by stability selection
            keep &= np.asarray(time_keep[:n], bool)
        rows = np.flatnonzero(keep)
        rows = rows[::stride]
        tr = rows[rows < n_train]
        te = rows[rows >= n_train]
        X_all = _columns(obs, des, i, labels)
        M_all = _nuisance(des, i, nuisance)
        y_all = des["R"][:, i]
        X, y, Q = _project(None if M_all is None else M_all[tr], X_all[tr], y_all[tr])
        sx = X.std(0) if standardize else np.ones(K)
        sx[sx < 1e-12] = np.inf                      # dead column (never active) -> weight 0
        sy = y.std() if standardize else 1.0
        Xs, ys = X / sx, y / max(sy, 1e-12)
        _, coefs, _ = lasso_path(Xs, ys, alphas=alphas, positive=True, precompute=True,
                                 max_iter=5000, tol=1e-6)
        coefs = coefs.T * sy / sx[None, :]           # (L, K) in original units
        coefs[:, ~np.isfinite(sx)] = 0.0
        coefs = np.nan_to_num(coefs)
        Wpath[:, i, :] = coefs
        res = y[:, None] - X @ coefs.T               # (n_tr, L)
        rss[:, i] = (res ** 2).sum(0)
        nobs[i] = len(tr)
        if held is not None and len(te) > 10:
            Xte, yte = X_all[te], y_all[te]
            for l in range(L):
                r_tr = y_all[tr] - X_all[tr] @ coefs[l]
                if M_all is not None:
                    g, *_ = np.linalg.lstsq(M_all[tr], r_tr, rcond=None)
                    pred = Xte @ coefs[l] + M_all[te] @ g
                else:
                    pred = Xte @ coefs[l]
                held[l] += np.mean((yte - pred) ** 2) / max(np.var(yte), 1e-12)
    if labels == "known":
        SE = Wpath * obs.is_exc[None, None, :]
        SI = Wpath * (~obs.is_exc)[None, None, :]
        pred_type = np.tile(obs.is_exc, (L, 1))
    else:
        WE, WI = Wpath[:, :, :N], Wpath[:, :, N:]
        if dale_assign:
            pred_type = WE.sum(1) >= WI.sum(1)                      # (L, N) per presynaptic j
            SE = WE * pred_type[:, None, :]
            SI = WI * (~pred_type)[:, None, :]
        else:
            pred_type = WE.sum(1) >= WI.sum(1)
            SE, SI = WE, WI
    name = f"residual_{obs.model.name}_{labels}"
    raw = (Wpath[:, :, :N], Wpath[:, :, N:]) if labels == "inferred" else None
    acf = _acf_time(des["R"], obs.dt)
    return Path(name, alphas, SE, SI, thr=1e-10, heldout=held,
                extra=dict(rss=rss, nobs=nobs, pred_type=pred_type, info=obs.info, raw_EI=raw,
                           acf_time=acf, neff_factor=min(1.0, obs.dt / max(acf, 1e-12))),
                runtime_s=time.time() - t0)


def select_time_scale(rec, model="fhn", candidates=(2.0, 5.0, 10.0, 20.0, 40.0), **kw):
    """Unsupervised choice of the time scale for a mismatched model: the candidate whose
    path reaches the lowest held-out residual error."""
    best, scores = None, {}
    for tau in candidates:
        p = fit(rec, model=model, time_scale=tau, heldout_frac=0.2, **kw)
        scores[tau] = float(np.min(p.heldout))
        if best is None or scores[tau] < scores[best]:
            best = tau
    return best, scores


def _acf_time(R, dt, max_lag=2000):
    """Integrated autocorrelation time of the residual (for an effective sample size)."""
    x = R[:, : min(R.shape[1], 10)]
    x = (x - x.mean(0)) / (x.std(0) + 1e-12)
    n = min(len(x), 20000)
    x = x[:n]
    f = np.fft.rfft(x, 2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[:max_lag] / n
    ac = ac.mean(1)
    ac = ac / ac[0]
    cut = np.argmax(ac < 0.05) if np.any(ac < 0.05) else max_lag
    return float(dt * (1 + 2 * ac[1:cut].sum()))


def fit_auto(rec, time_scale_grid=(1.0, 2.0, 5.0, 10.0), kernel_tau_grid=(2.0, 3.0, 5.0, 8.0),
             **kw):
    """Choose the unknown nuisance constants of a MISMATCHED model blindly: the time scale
    (ms per model time unit) and, for drive='kernel', the synaptic kernel time constant,
    by minimum held-out residual error.  Then refit with the chosen values."""
    ts_auto = kw.get("time_scale") == "auto"
    kt_auto = kw.get("kernel_tau_ms") == "auto"
    ts_grid = time_scale_grid if ts_auto else [kw.get("time_scale")]
    kt_grid = kernel_tau_grid if (kt_auto and kw.get("drive") == "kernel") else [
        None if kt_auto else kw.get("kernel_tau_ms")]
    scores, best = {}, None
    for ts in ts_grid:
        for kt in kt_grid:
            k2 = dict(kw, time_scale=ts, kernel_tau_ms=kt, heldout_frac=0.2)
            p = fit(rec, **k2)
            sc = float(np.min(p.heldout))
            scores[f"{ts}|{kt}"] = sc
            if best is None or sc < best[0]:
                best = (sc, ts, kt)
    _, ts, kt = best
    p = fit(rec, **dict(kw, time_scale=ts, kernel_tau_ms=kt))
    p.extra["auto"] = dict(time_scale=ts, kernel_tau_ms=kt, scores=scores)
    return p
