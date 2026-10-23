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
