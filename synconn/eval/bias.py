"""Correlation-induced bias check (after Das & Fiete, Nat Neurosci 2020).

False-positive rate among UNCONNECTED directed pairs, binned by the pairwise correlation
of their subthreshold voltages.  If an estimator 'explains away' poorly, FPR rises with
correlation."""
from __future__ import annotations

import numpy as np

from ..recording import spike_mask


def voltage_correlation(rec, pad=None):
    V = rec.V.astype(float).copy()
    m = spike_mask(rec, pad if pad is not None else rec.meta.get("spike_pad", 5.0))
    for i in range(rec.N):
        if (~m[:, i]).any():
            V[m[:, i], i] = np.median(V[~m[:, i], i])
    C = np.corrcoef(V.T)
    return np.nan_to_num(C)


def fpr_by_correlation(A, pred_any, C, n_bins=4):
    N = A.shape[0]
    off = ~np.eye(N, dtype=bool)
    neg = off & ~A
    c = np.abs(C[neg])
    p = pred_any[neg]
    edges = np.quantile(c, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-12
    out = []
    for b in range(n_bins):
        sel = (c >= edges[b]) & (c < edges[b + 1])
        out.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]), n=int(sel.sum()),
                        fp=int(p[sel].sum()), fpr=float(p[sel].mean()) if sel.any() else np.nan))
    return out
