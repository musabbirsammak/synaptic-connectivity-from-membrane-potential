#!/usr/bin/env python
"""Run (part of) a benchmark experiment.

  python scripts/run_benchmark.py configs/03_pilot_benchmark.yaml --jobs 4
  python scripts/run_benchmark.py configs/03_pilot_benchmark.yaml --shard $SLURM_ARRAY_TASK_ID/50
  python scripts/run_benchmark.py configs/00_smoke.yaml --methods mclrl residual_fhn --list

Finished jobs are skipped, so the same command resumes an interrupted run.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from synconn.bench import data_config, get_recording, job_list, load_config, run_job  # noqa: E402


def _git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def _worker(args):
    cfg, job, out, cache, methods = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return job["job_id"], run_job(cfg, job, out, cache, methods=methods)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", default=None, help="k/n: run every n-th job starting at k")
    ap.add_argument("--cache", default="data")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.config, os.path.join(out, "config.yaml"))
    with open(os.path.join(out, "git_commit.txt"), "w") as f:
        f.write(_git_hash() + "\n")
    jobs = job_list(cfg)
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        jobs = jobs[k::n]
    print(f"{cfg['name']}: {len(jobs)} jobs -> {out}")
    if args.list:
        for j in jobs:
            print(j["job_id"], j["cond"])
        return
    t0 = time.time()
    # simulate every needed network once, before workers start (no write races)
    seen = set()
    for j in jobs:
        dc = data_config(cfg, j["cond"])
        key = (str(sorted(dc.items(), key=str)), j["network"])
        if key not in seen and dc.get("model") != "ht":
            seen.add(key)
            get_recording(dc, j["network"], args.cache)
    if args.jobs <= 1:
        for j in jobs:
            st = run_job(cfg, j, out, args.cache, methods=args.methods)
            print(f"[{time.time() - t0:7.0f}s] {j['job_id']}: {st}", flush=True)
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            futs = [ex.submit(_worker, (cfg, j, out, args.cache, args.methods)) for j in jobs]
            for f in as_completed(futs):
                jid, st = f.result()
                print(f"[{time.time() - t0:7.0f}s] {jid}: {st}", flush=True)


if __name__ == "__main__":
    main()
