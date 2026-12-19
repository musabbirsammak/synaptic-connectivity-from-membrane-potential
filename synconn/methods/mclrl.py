"""MCLRL: Multi-Class Logistic Regression with L1 penalisation (Nieus et al. 2022).

For every target neuron i and bin t:
    log P(y_i^t = +1 | x^{t-1}) / P(y_i^t = 0 | x^{t-1}) = b_i^+ + sum_j theta^+_{j->i} x_j^{t-1}
    log P(y_i^t = -1 | x^{t-1}) / P(y_i^t = 0 | x^{t-1}) = b_i^- + sum_j theta^-_{j->i} x_j^{t-1}
minimising the class-reweighted negative log-likelihood (King & Zeng rare-event weights:
class a weighted by the number of bins NOT in class a) plus lambda * sum |theta|.

Implementation: all N targets are solved at once with FISTA (proximal gradient with
Nesterov momentum and adaptive restart) on a sparse spike matrix, warm-started along a
decreasing lambda path.  This is ~100x faster than looping scikit-learn's saga over
targets and gives exact zeros.  `fit_sklearn` is kept as a reference implementation.

Deviation from the paper (documented): an unpenalised intercept per class and target
is included (`intercept=True`); set False to match Eq. 4 literally.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .base import Path, lambda_grid


def _weights(Y):
    """Sample weights (T, N): class a gets (#bins not in a), normalised to mean 1."""
    T, N = Y.shape
    Wt = np.empty((T, N))
    for i in range(N):
        y = Y[:, i]
        counts = {a: np.sum(y == a) for a in (-1, 0, 1)}
        w = {a: (T - counts[a]) if counts[a] > 0 else 0.0 for a in (-1, 0, 1)}
        col = np.select([y == -1, y == 0, y == 1], [w[-1], w[0], w[1]])
        Wt[:, i] = col / max(col.mean(), 1e-12)
    return Wt


class _Problem:
    def __init__(self, X, Y, intercept=True, weighting="kingzeng"):
        # predictor: spikes in the previous bin; response: PSP class in this bin
        self.Xs = sp.csr_matrix(X[:-1].astype(float))
        self.Y = Y[1:].astype(int)
        self.T, self.N = self.Y.shape
        self.Wt = _weights(self.Y) if weighting == "kingzeng" else np.ones((self.T, self.N))
        self.Ind = np.stack([(self.Y == 1), (self.Y == -1)]).astype(float)   # (2, T, N)
        self.intercept = intercept
        XtX = (self.Xs.T @ self.Xs).toarray()
        if intercept:
            s = np.asarray(self.Xs.sum(0)).ravel()
            XtX = np.block([[XtX, s[:, None]], [s[None, :], np.array([[self.T]])]])
        self.L = 0.5 * self.Wt.max() * np.linalg.eigvalsh(XtX).max() / self.T + 1e-12
        self.diag = np.eye(self.N, dtype=bool)

    def loss_grad(self, Th, b, want_grad=True, rows=None):
        Xs, Y, Wt, Ind = self.Xs, self.Y, self.Wt, self.Ind
        if rows is not None:
            Xs, Wt, Ind = Xs[rows], Wt[rows], Ind[:, rows]
        T = Xs.shape[0]
        Z = np.stack([Xs @ Th[c].T + b[c][None, :] for c in range(2)])        # (2, T, N)
        m = np.maximum(Z.max(0), 0.0)
        lse = m + np.log(np.exp(-m) + np.exp(Z[0] - m) + np.exp(Z[1] - m))
        loss = np.sum(Wt * (lse - (Ind * Z).sum(0))) / T
        if not want_grad:
            return loss
        P = np.exp(Z - lse[None])
        R = Wt[None] * (P - Ind) / T                                          # (2, T, N)
        gTh = np.stack([(Xs.T @ R[c]).T for c in range(2)])                   # (2, N, N)
        gb = R.sum(1) if self.intercept else np.zeros_like(b)
        return loss, gTh, gb


def _fista(prob, lam, Th, b, max_iter=500, tol=1e-6):
    step = 1.0 / prob.L
    Th_y, b_y, tk = Th.copy(), b.copy(), 1.0
    loss_old = np.inf
    for it in range(max_iter):
        loss, gTh, gb = prob.loss_grad(Th_y, b_y)
        Z = Th_y - step * gTh
        Th_new = np.sign(Z) * np.maximum(np.abs(Z) - step * lam, 0.0)
        Th_new[:, prob.diag] = 0.0
        b_new = b_y - step * gb
        tk_new = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        # adaptive restart (O'Donoghue & Candes) on the generalised gradient
        if np.sum((Th_y - Th_new) * (Th_new - Th)) > 0:
            tk_new, Th_y, b_y = 1.0, Th_new.copy(), b_new.copy()
        else:
            mom = (tk - 1) / tk_new
            Th_y = Th_new + mom * (Th_new - Th)
            b_y = b_new + mom * (b_new - b)
        dmax = np.abs(Th_new - Th).max() if Th.size else 0.0
        Th, b, tk = Th_new, b_new, tk_new
        if it > 10 and dmax < tol and abs(loss_old - loss) < tol * max(1.0, abs(loss)):
            break
        loss_old = loss
    return Th, b, it + 1


def fit(ev, lambdas=None, n_lambdas=20, lambda_ratio=1e-2, intercept=True, max_iter=500,
        tol=1e-6, heldout_frac=0.0, weighting="kingzeng", verbose=False, time_keep=None):
    """Fit the MCLRL path.  ev: dict with X (T, N) spikes, Y (T, N) in {-1,0,1}.

    heldout_frac > 0: fit on the first (1 - f) of the bins and record the weighted NLL on
    the rest (used for blind lambda selection); the reported path is from the training part.
    """
    t0 = time.time()
    X, Y = ev["X"], ev["Y"]
    n_train = int(round(X.shape[0] * (1 - heldout_frac)))
    if time_keep is not None:                         # stability selection: keep (t-1, t) pairs
        keep = np.flatnonzero(np.asarray(time_keep[1:n_train], bool)) + 1
        # _Problem pairs X[:-1] with Y[1:], so pad one dummy row on each side
        prob = _Problem(np.vstack([X[keep - 1], X[:1]]), np.vstack([Y[:1], Y[keep]]),
                        intercept, weighting)
    else:
        prob = _Problem(X[:n_train], Y[:n_train], intercept, weighting)
    N = prob.N
    Th = np.zeros((2, N, N))
    b = np.zeros((2, N))
    if intercept:                              # intercept-only fit
        for _ in range(300):
            _, _, gb = prob.loss_grad(Th, b)
            b -= gb / prob.L
    _, gTh, _ = prob.loss_grad(Th, b)
    lmax = np.abs(gTh).max()
    if lambdas is None:
        lambdas = lambda_grid(lmax, n_lambdas, lambda_ratio)
    lambdas = np.sort(np.asarray(lambdas, float))[::-1]
    SE, SI, held, iters = [], [], [], []
    test = None
    if heldout_frac > 0:
        test = _Problem(X[n_train - 1:], Y[n_train - 1:], intercept, weighting)
    for lam in lambdas:
        Th, b, it = _fista(prob, lam, Th, b, max_iter, tol)
        iters.append(it)
        SE.append(np.maximum(Th[0], 0.0))
        SI.append(np.maximum(Th[1], 0.0))
        if test is not None:
            held.append(test.loss_grad(Th, b, want_grad=False))
        if verbose:
            print(f"  lambda={lam:.4g}  iters={it}  links={(Th > 0).any(0).sum()}")
    return Path("mclrl", lambdas, np.array(SE), np.array(SI), thr=1e-8,
                heldout=np.array(held) if held else None,
                extra=dict(lambda_max=lmax, iters=iters), runtime_s=time.time() - t0)


def fit_sklearn(ev, C_values, solver="saga", random_state=0, max_iter=2000):
    """Reference implementation with scikit-learn (slow).  C = 1 / lambda (sum-loss units)."""
    from sklearn.linear_model import LogisticRegression
    import warnings
    warnings.filterwarnings("ignore")
    X, Y = ev["X"][:-1].astype(float), ev["Y"][1:]
    N = X.shape[1]
    SE, SI = [], []
    for C in C_values:
        se, si = np.zeros((N, N)), np.zeros((N, N))
        for i in range(N):
            Xi = X.copy()
            Xi[:, i] = 0
            clf = LogisticRegression(penalty="l1", C=C, solver=solver, class_weight="balanced",
                                     max_iter=max_iter, random_state=random_state)
            clf.fit(Xi, Y[:, i])
            Wc = {c: np.zeros(N) for c in (-1, 0, 1)}
            if len(clf.classes_) == 2:
                Wc[int(clf.classes_[1])] = clf.coef_[0]
                Wc[int(clf.classes_[0])] = 0 * clf.coef_[0]
            else:
                for c, w in zip(clf.classes_, clf.coef_):
                    Wc[int(c)] = w
            se[i] = np.maximum(Wc[1] - Wc[0], 0)
            si[i] = np.maximum(Wc[-1] - Wc[0], 0)
        SE.append(se)
        SI.append(si)
    return Path("mclrl_sklearn", 1.0 / np.asarray(C_values), np.array(SE), np.array(SI), thr=0.5)
