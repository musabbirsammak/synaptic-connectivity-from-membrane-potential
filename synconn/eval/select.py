"""Choosing lambda WITHOUT ground truth.

Every rule returns predicted link matrices (pe, pi) plus a short description, so rules
that pick one global lambda and rules that pick per-neuron lambdas (BIC) or no lambda
at all (stability selection) are scored identically.

    heldout    largest lambda whose held-out loss is within `tol` of the minimum
    bic        per target neuron, BIC with an effective sample size (residual regression)
    dale       Nieus et al.: first lambda where the Dale precision index reaches 1
               (only for sign-free outputs: MCLRL, residual with inferred labels)
    stability  Meinshausen & Buehlmann (2010) on random halves of time blocks
"""
from __future__ import annotations

import numpy as np

from .metrics import dale_precision


def _at(path, l):
    pe, pi, _ = path.links(l)
    return pe, pi


def by_heldout(path, tol=0.0):
    h = path.heldout
    if h is None or len(h) == 0:
        return None
    ok = np.flatnonzero(h <= h.min() * (1 + tol) if h.min() > 0 else h <= h.min() + tol)
    l = int(ok[np.argmax(path.lambdas[ok])])
    return dict(idx=l, lambda_=float(path.lambdas[l]), links=_at(path, l), rule=f"heldout(tol={tol})")


def by_bic(path):
    rss, nobs = path.extra.get("rss"), path.extra.get("nobs")
    if rss is None:
        return None
    factor = path.extra.get("neff_factor", 1.0)        # samples -> independent samples
    L, N, _ = path.SE.shape
    pe = np.zeros((N, N), bool)
    pi = np.zeros((N, N), bool)
    lam_i = np.zeros(N)
    for i in range(N):
        n = max(nobs[i], 2)
        ne = max(n * factor, 2.0)
        k = ((path.SE[:, i, :] > path.thr) | (path.SI[:, i, :] > path.thr)).sum(1)
        bic = ne * np.log(np.maximum(rss[:, i], 1e-300) / n) + k * np.log(ne)
        l = int(np.argmin(bic))
        lam_i[i] = path.lambdas[l]
        pe[i] = path.SE[l, i] > path.thr
        pi[i] = path.SI[l, i] > path.thr
    return dict(idx=None, lambda_=float(np.median(lam_i)), links=(pe, pi), rule="bic")


def by_dale(path, is_exc, SE=None, SI=None):
    """lambda_Dale = max over {exc, inh} of the first lambda of the Dpi = 1 plateau."""
    SE = path.SE if SE is None else SE
    SI = path.SI if SI is None else SI
    order = np.argsort(path.lambdas)                   # small -> large lambda
    D = np.array([dale_precision(SE[l] > path.thr, SI[l] > path.thr, is_exc) for l in order])
    lam_sorted = path.lambdas[order]
    chosen = []
    for c in range(2):
        d = D[:, c]
        idx = None
        for k in range(len(d)):
            if np.all(d[k:] >= 1 - 1e-12):
                idx = k
                break
        if idx is None:
            idx = int(np.argmax(d))
        chosen.append(lam_sorted[idx])
    lam = max(chosen)
    l = int(np.flatnonzero(path.lambdas == lam)[0])
    return dict(idx=l, lambda_=float(lam), links=_at(path, l), rule="dale",
                dale_curve=dict(lambda_=lam_sorted.tolist(), exc=D[:, 0].tolist(), inh=D[:, 1].tolist()))


def time_blocks(n, block, rng, frac=0.5):
    nb = int(np.ceil(n / block))
    pick = rng.permutation(nb)[: int(round(frac * nb))]
    keep = np.zeros(n, bool)
    for b in pick:
        keep[b * block:(b + 1) * block] = True
    return keep


def stability(fit_fn, n_time, block, B=20, pi_thr=0.8, q_frac=0.3, seed=0):
    """fit_fn(time_keep) -> Path on a FIXED lambda grid.  Complementary-pairs subsampling
    of contiguous time blocks (to respect autocorrelation).

    Lambdas are restricted to the range where the average number of selected links is at
    most q_frac * N(N-1); a link is stable if its selection frequency exceeds pi_thr
    somewhere in that range.  Type = majority vote of exc vs inh selections."""
    rng = np.random.default_rng(seed)
    fe = fi = None
    count = 0
    for _ in range(B // 2):
        keep = time_blocks(n_time, block, rng, 0.5)
        for k in (keep, ~keep):
            p = fit_fn(k)
            se = p.SE > p.thr
            si = p.SI > p.thr
            fe = se.astype(float) if fe is None else fe + se
            fi = si.astype(float) if fi is None else fi + si
            count += 1
            lambdas = p.lambdas
    fe /= count
    fi /= count
    fa = np.maximum(fe, fi)
    N = fa.shape[1]
    off = ~np.eye(N, dtype=bool)
    n_sel = np.array([(fa[l][off]).sum() for l in range(len(lambdas))])
    allowed = n_sel <= q_frac * off.sum()
    if not allowed.any():
        allowed[np.argmax(lambdas)] = True
    fmax = fa[allowed].max(0)
    stable = (fmax >= pi_thr) & off
    typ_e = fe[allowed].max(0) >= fi[allowed].max(0)
    return dict(idx=None, lambda_=float(lambdas[allowed].min()), links=(stable & typ_e, stable & ~typ_e),
                rule=f"stability(pi={pi_thr},q={q_frac})", freq=fa)


def _otsu(x, nbins=64):
    if x.size < 4:
        return -np.inf
    h, e = np.histogram(x, nbins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return c[int(np.argmax(between[:-1]))] if len(between) > 1 else c[0]


def by_gap(path, base="heldout", is_exc=None, tol=0.0, raw=None):
    """Two-step rule: take the (dense) held-out-optimal path point, then split the
    log-weights of its links into 'real' and 'leak' with Otsu's threshold, separately for
    excitatory and inhibitory scores.  Uses only the inferred weights."""
    if base == "heldout" and path.heldout is not None and len(path.heldout):
        l = by_heldout(path, tol)["idx"]
    else:
        l = int(np.argmin(path.lambdas))
    if raw is not None:
        # unknown types: threshold the excitatory-like and inhibitory-like weights first,
        # then give each presynaptic neuron the type with the larger surviving weight
        WE, WI = raw[0][l], raw[1][l]
        masks = []
        for Wx in (WE, WI):
            w = Wx[Wx > path.thr]
            th = _otsu(np.log10(w)) if w.size >= 4 else -np.inf
            masks.append(Wx > 10 ** th)
        typ = (WE * masks[0]).sum(0) >= (WI * masks[1]).sum(0)
        return dict(idx=l, lambda_=float(path.lambdas[l]),
                    links=(masks[0] & typ[None, :], masks[1] & ~typ[None, :]), rule="gap(otsu,dale)")
    out = []
    for S in (path.SE[l], path.SI[l]):
        w = S[S > path.thr]
        if w.size < 4:
            out.append(S > path.thr)
            continue
        th = _otsu(np.log10(w))
        out.append(S > 10 ** th)
    return dict(idx=l, lambda_=float(path.lambdas[l]), links=tuple(out), rule="gap(otsu)")
