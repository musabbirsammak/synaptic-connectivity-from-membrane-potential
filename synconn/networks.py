"""Network topologies and ground-truth coupling matrices.

Convention used everywhere in this project:
    A[i, j] = True   A synapse from presynaptic neuron j to postsynaptic neuron i
    W[i, j] >= 0     maximal conductance of that synapse j. 0 = no synapse
    is_exc[j]        type of neuron j. it fixes the sign of every synapse in column j
"""
from __future__ import annotations

import numpy as np

CLUSTER_CENTRES = np.array([[0.2, 0.2], [0.2, 0.8], [0.8, 0.2], [0.8, 0.8]])


def _place(N, kind, rng, cluster_radius=0.2):
    # For random and Gauss wiring, each neuron gets a random (x, y) 
    # in the 1×1 square.
    if kind != "cluster":
        return rng.random((N, 2))
    
    # For clusters, each neuron gets a cluster label 0, 1, 2 or 3, about equally 
    # many each, in shuffled order (Nieus et al. 2022). 
    lab = np.arange(N) % 4
    rng.shuffle(lab)

    # places each neuron at a random point inside a circle of radius 0.2 
    # around its cluster's centre.
    r = cluster_radius * np.sqrt(rng.random(N))
    th = 2 * np.pi * rng.random(N)
    return CLUSTER_CENTRES[lab] + np.c_[r * np.cos(th), r * np.sin(th)]


def make_topology(N=20, kind="random", p=0.3, sigma=0.2, frac_exc=0.8, seed=0):
    """Return (A, is_exc, pos).

    kind = 'random'  : Erdos-Renyi, each directed link with probability p
           'gauss'   : neurons uniform in the unit square, P(link) = c * exp(-d^2 / 2 sigma^2)
           'cluster' : 4 spatial clusters + the same Gaussian rule
    
    For 'gauss' and 'cluster' the constant c is calibrated so that the expected link
    density equals p (the paper's normalised Gaussian exceeds 1 for sigma = 0.2).
    """
    rng = np.random.default_rng(seed)
    
    is_exc = np.zeros(N, bool)
    is_exc[rng.permutation(N)[: int(round(frac_exc * N))]] = True
    
    pos = _place(N, kind, rng)
    off = ~np.eye(N, dtype=bool)
    
    if kind == "random":
        P = np.full((N, N), p)
    elif kind in ("gauss", "cluster"):
        # computes the squared distance between every pair of neurons
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        # G = 1 for neurons in the same place, and close to 0 for far apart ones.
        G = np.exp(-d2 / (2 * sigma ** 2))
        # scales G so that the average probability is still p
        c = p / G[off].mean()
        # keeps every probability between 0 and 1.
        P = np.clip(c * G, 0, 1)
    else:
        raise ValueError(f"unknown topology {kind}")
    
    A = (rng.random((N, N)) < P) & off
    return A, is_exc, pos


def make_weights(A, is_exc, g_exc, g_inh, weight_cv=0.0, seed=0):
    """W = A * g(type of presynaptic neuron), optionally log-normally heterogeneous."""
    rng = np.random.default_rng(seed + 7919)
    g = np.where(is_exc, g_exc, g_inh)[None, :] * np.ones_like(A, dtype=float)
    if weight_cv > 0:
        s2 = np.log(1 + weight_cv ** 2)
        g = g * rng.lognormal(-s2 / 2, np.sqrt(s2), size=A.shape)
    return A * g


def sparseness(A):
    """Fraction of existing links over N^2 (Nieus et al. Eq. 1), in percent."""
    return 100.0 * A.sum() / A.shape[0] ** 2
