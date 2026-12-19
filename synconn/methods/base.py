"""Common output of every inference method: a regularisation path.

For each lambda on the path a method returns two non-negative score matrices
    SE[l, i, j]  evidence for an EXCITATORY synapse j -> i
    SI[l, i, j]  evidence for an INHIBITORY synapse j -> i
A link is predicted when its score exceeds `thr` (0 for exact-zero L1 solvers).
This makes MCLRL (separate E/I log-odds) and the conductance-based methods (one W >= 0
whose sign comes from E_j) directly comparable with the paper's MCC(exc/inh/all).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Path:
    method: str
    lambdas: np.ndarray            # (L,)  as used by the method (its own units)
    SE: np.ndarray                 # (L, N, N)
    SI: np.ndarray                 # (L, N, N)
    thr: float = 1e-8
    heldout: np.ndarray = None     # (L,) held-out loss (lower = better), if computed
    extra: dict = field(default_factory=dict)
    runtime_s: float = 0.0

    @property
    def L(self):
        return len(self.lambdas)

    def links(self, l):
        """Boolean (exc, inh, any) predicted link matrices at path index l."""
        e = self.SE[l] > self.thr
        i = self.SI[l] > self.thr
        return e, i, e | i

    def entry_scores(self):
        """Continuous link score = (rank of) the largest lambda at which the link is present.
        Used for ROC / partial AUC over all thresholds."""
        order = np.argsort(-self.lambdas)          # large -> small lambda
        N = self.SE.shape[1]
        score = np.zeros((N, N))
        for rank, l in enumerate(order):
            _, _, a = self.links(l)
            newly = a & (score == 0)
            score[newly] = self.L - rank
        return score

    def save(self, fn):
        np.savez_compressed(fn, method=self.method, lambdas=self.lambdas, SE=self.SE.astype(np.float32),
                            SI=self.SI.astype(np.float32), thr=self.thr,
                            heldout=self.heldout if self.heldout is not None else np.array([]),
                            runtime_s=self.runtime_s)


def split_signed(W, is_exc):
    """Conductance matrix W >= 0 with presynaptic types -> (SE, SI)."""
    W = np.asarray(W)
    return W * is_exc[None, :], W * (~is_exc)[None, :]


def lambda_grid(lmax, n=20, ratio=1e-3):
    return lmax * np.logspace(0, np.log10(ratio), n)
