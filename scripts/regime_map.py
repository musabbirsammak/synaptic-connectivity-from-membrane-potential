#!/usr/bin/env python
"""Exercise 3: map asynchronous vs synchronous regimes.

Sweeps coupling gain and shared background input; records mean firing rate and mean
pairwise subthreshold correlation.  Use the map to pick levels for the synchrony factor.

  python scripts/regime_map.py --model fhn --N 20 --T 3000 --out results/regime_map_fhn
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synconn.sim.simulate import simulate, network_stats  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fhn")
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--T", type=float, default=3000)
    ap.add_argument("--gains", type=float, nargs="*", default=[0.5, 1, 2, 4, 8])
    ap.add_argument("--shared", type=float, nargs="*", default=[0, 0.005, 0.01, 0.02])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/regime_map")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = np.zeros((len(a.gains), len(a.shared)))
    C = np.zeros_like(R)
    rows = []
    for i, g in enumerate(a.gains):
        for j, sh in enumerate(a.shared):
            rec = simulate(dict(model=a.model, N=a.N, T=a.T, coupling_gain=g, sim=dict(shared_rate=sh)), a.seed)
            st = network_stats(rec)
            R[i, j], C[i, j] = st["rate_mean"], st["corr_mean"]
            rows.append(dict(gain=g, shared_rate=sh, **st))
            print(rows[-1], flush=True)
    with open(os.path.join(a.out, "regime_map.json"), "w") as f:
        json.dump(rows, f, indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, M, t in ((axes[0], R, "mean rate (Hz)"), (axes[1], C, "mean |corr|")):
        im = ax.imshow(M, origin="lower", cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(a.shared)))
        ax.set_xticklabels(a.shared)
        ax.set_yticks(range(len(a.gains)))
        ax.set_yticklabels(a.gains)
        ax.set_xlabel("shared input rate (/ms)")
        ax.set_ylabel("coupling gain")
        ax.set_title(t, fontsize=9)
        for (ii, jj), v in np.ndenumerate(M):
            ax.text(jj, ii, f"{v:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "regime_map.png"), dpi=200)
