#!/usr/bin/env python
"""Statistics, tables and figures for one experiment.

  python scripts/analyze.py configs/03_pilot_benchmark.yaml
Writes results/<exp>/analysis/{long,per_network,summary,tests}.csv, table.tex and figures.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synconn.analysis import analyze  # noqa: E402
from synconn.bench import load_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = analyze(cfg["out"], cfg)
    import pandas as pd
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    s = res["summary"]
    print(s[["condition", "method", "rule", "n_networks", "mcc_median", "mcc_q25", "mcc_q75", "sign_err",
             "runtime_s"]].round(3).to_string(index=False))
    if len(res["tests"]):
        t = res["tests"]
        for fam in ("confirmatory", "exploratory"):
            sub = t[t.family == fam]
            if len(sub):
                print(f"\n{fam.upper()} paired tests (per-network MCC, Wilcoxon, Holm within family):")
                print(sub.drop(columns="family").round(4).to_string(index=False))
    print(f"\n-> {res['adir']}")
