#!/usr/bin/env python
"""Simulate ground-truth networks (FHN or HH) from a config and print regime statistics.

  python scripts/simulate.py configs/02_matched_physics.yaml --seeds 0 1 2
Hill-Tononi data come from sim_nest/nest_ht.py (separate `sim` environment).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synconn.bench import get_recording, load_config  # noqa: E402
from synconn.sim.simulate import network_stats  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--cache", default="data")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for s in args.seeds if args.seeds is not None else cfg.get("networks", [0]):
        rec = get_recording(cfg["data"], s, args.cache)
        print(s, {k: round(v, 3) if isinstance(v, float) else v for k, v in network_stats(rec).items()})
