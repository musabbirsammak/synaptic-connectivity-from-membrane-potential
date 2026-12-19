"""Scoring of an inferred connectome against the structural one.

All metrics are computed over the N(N-1) off-diagonal directed pairs.  Following
Nieus et al. (2022) we report three confusion matrices:
    exc : truth = links from excitatory neurons,  prediction = predicted excitatory links
    inh : the same for inhibitory
    all : any link, regardless of sign
plus sign errors (true links found with the wrong type) and weight recovery.
"""
from __future__ import annotations

import numpy as np


def confusion(t, p):
    t, p = np.asarray(t, bool).ravel(), np.asarray(p, bool).ravel()
    return dict(TP=int(np.sum(t & p)), FP=int(np.sum(~t & p)), FN=int(np.sum(t & ~p)),
                TN=int(np.sum(~t & ~p)))


def mcc_from(c):
    TP, FP, FN, TN = c["TP"], c["FP"], c["FN"], c["TN"]
    den = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return float((TP * TN - FP * FN) / den) if den > 0 else 0.0


def rates_from(c):
    TP, FP, FN, TN = c["TP"], c["FP"], c["FN"], c["TN"]
    tpr = TP / (TP + FN) if TP + FN else 0.0
    fpr = FP / (FP + TN) if FP + TN else 0.0
    prec = TP / (TP + FP) if TP + FP else 0.0
    return dict(tpr=tpr, fpr=fpr, precision=prec, youden=tpr - fpr,
                accuracy=(TP + TN) / max(TP + FP + FN + TN, 1))


def mcc(t, p):
    return mcc_from(confusion(t, p))


def score_links(A, is_exc, pe, pi, W_true=None, W_hat=None):
    """A: true adjacency; pe/pi: predicted exc/inh link matrices (bool)."""
    N = A.shape[0]
    off = ~np.eye(N, dtype=bool)
    te = A & is_exc[None, :]
    ti = A & ~is_exc[None, :]
    pa = pe | pi
    out = {}
    for name, t, p in (("exc", te, pe), ("inh", ti, pi), ("all", A, pa)):
        c = confusion(t[off], p[off])
        out[f"mcc_{name}"] = mcc_from(c)
        for k, v in rates_from(c).items():
            out[f"{k}_{name}"] = v
        out.update({f"{k}_{name}": v for k, v in c.items()})
    found = A & pa & off
    wrong = (found & te & ~pe & pi) | (found & ti & ~pi & pe)
    out["sign_err"] = float(wrong.sum() / max(found.sum(), 1))
    out["n_pred"] = int(pa[off].sum())
    out["n_true"] = int(A[off].sum())
    if W_true is not None and W_hat is not None and A.sum() > 2:
        a, b = W_true[A], W_hat[A]
        out["w_corr"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
        out["w_rel_err"] = float(np.median(np.abs(b - a) / np.maximum(a, 1e-12)))
    return out


def score_path(path, A, is_exc, W_true=None):
    """List of metric dicts, one per lambda on the path."""
    rows = []
    for l in range(path.L):
        pe, pi, _ = path.links(l)
        W_hat = path.SE[l] + path.SI[l] if W_true is not None else None
        r = score_links(A, is_exc, pe, pi, W_true, W_hat)
        r["lambda"] = float(path.lambdas[l])
        rows.append(r)
    return rows


def roc_from_scores(A, score):
    """ROC over all thresholds of a continuous link score (off-diagonal pairs)."""
    N = A.shape[0]
    off = ~np.eye(N, dtype=bool)
    t, s = A[off].astype(bool), score[off]
    thr = np.unique(s)[::-1]
    P, Nn = t.sum(), (~t).sum()
    tpr, fpr = [0.0], [0.0]
    for th in thr:
        p = s >= th
        tpr.append(np.sum(p & t) / max(P, 1))
        fpr.append(np.sum(p & ~t) / max(Nn, 1))
    if fpr[-1] < 1:
        tpr.append(1.0)
        fpr.append(1.0)
    return np.array(fpr), np.array(tpr)


def partial_auc(fpr, tpr, max_fpr=0.1, standardize=True):
    """Area under ROC for FPR in [0, max_fpr]; McClish-standardised to [0.5, 1] if asked."""
    o = np.argsort(fpr, kind="stable")
    f, t = fpr[o], tpr[o]
    stop = np.searchsorted(f, max_fpr, side="right")
    f2 = np.r_[f[:stop], max_fpr]
    t2 = np.r_[t[:stop], np.interp(max_fpr, f, t)]
    a = np.trapezoid(t2, f2) if hasattr(np, "trapezoid") else np.trapz(t2, f2)
    if not standardize:
        return float(a)
    mn, mx = 0.5 * max_fpr ** 2, max_fpr
    return float(0.5 * (1 + (a - mn) / (mx - mn)))


def summarize_path(rows):
    """Peak MCC(all) over lambda and the width of the near-optimal plateau."""
    m = np.array([r["mcc_all"] for r in rows])
    lam = np.array([r["lambda"] for r in rows])
    k = int(np.argmax(m))
    good = m >= 0.95 * m[k]
    width = float(np.log10(lam[good].max() / lam[good].min())) if good.sum() > 1 else 0.0
    return dict(oracle_idx=k, oracle_mcc_all=float(m[k]), oracle_lambda=float(lam[k]),
                oracle_mcc_exc=rows[k]["mcc_exc"], oracle_mcc_inh=rows[k]["mcc_inh"],
                plateau_decades=width)


# ------------------------------------------------------------- Dale's principle
def dale_precision(pe, pi, is_exc):
    """Dale precision index (Nieus et al. Eq. 5-6) computed on inferred links:
    for presynaptic neuron j, Dpi(j) = 1 - (# links of the wrong type) / (# links).
    Returns (mean Dpi over excitatory neurons, mean Dpi over inhibitory neurons)."""
    N = pe.shape[0]
    off = ~np.eye(N, dtype=bool)
    ne = (pe & off).sum(0)
    ni = (pi & off).sum(0)
    tot = ne + ni
    wrong = np.where(is_exc, ni, ne)
    dpi = np.where(tot > 0, 1 - wrong / np.maximum(tot, 1), 1.0)
    return float(dpi[is_exc].mean()) if is_exc.any() else 1.0, \
        float(dpi[~is_exc].mean()) if (~is_exc).any() else 1.0
