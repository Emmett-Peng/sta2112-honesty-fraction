#!/usr/bin/env python
"""
Run ONE task of a study (one cell x one chunk of replicates).

SLURM usage (task id comes from SLURM_ARRAY_TASK_ID, 1-based):
    python run_sim.py --study core

Helpers (stdlib only -- safe on a login node):
    python run_sim.py --study core --count     # number of array tasks (for --array=1-N)
    python run_sim.py --study core --list      # task -> (cell, reps) table

Local usage:
    python run_sim.py --study pilot --task-id 1 --out results_local

Each task writes three gzip-CSV files and is skipped if they already exist, so a
failed/timed-out array can simply be resubmitted.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import config as cfg


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, choices=sorted(cfg.STUDIES))
    ap.add_argument("--task-id", type=int, default=None,
                    help="1-based task index; defaults to $SLURM_ARRAY_TASK_ID")
    ap.add_argument("--reps", type=int, default=None,
                    help="override replicates per cell (e.g. 150 for the fallback plan)")
    ap.add_argument("--reps-per-task", type=int,
                    default=int(os.environ.get("REPS_PER_TASK", cfg.REPS_PER_TASK)))
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "results"))
    ap.add_argument("--n-test", type=int, default=cfg.N_TEST)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    return ap.parse_args()


def main():
    a = parse_args()
    tasks = cfg.build_tasks(a.study, a.reps, a.reps_per_task)
    spec = cfg.STUDIES[a.study]

    if a.count:
        print(len(tasks))
        return
    if a.list:
        for t, (ci, r0, r1) in enumerate(tasks, 1):
            print(f"{t:5d}  {spec['cells'][ci].key:40s} reps {r0}-{r1 - 1}")
        return

    tid = a.task_id if a.task_id is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "1"))
    if not 1 <= tid <= len(tasks):
        sys.exit(f"task id {tid} out of range 1..{len(tasks)} for study '{a.study}' "
                 f"(reps={a.reps}, reps_per_task={a.reps_per_task})")
    ci, r0, r1 = tasks[tid - 1]
    cell = spec["cells"][ci]

    outdir = os.path.join(a.out, a.study)
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.join(outdir, f"task_{tid:05d}")
    paths = {k: f"{stem}.{k}.csv.gz" for k in ("reps", "leaves", "points")}
    if not a.force and all(os.path.exists(p) for p in paths.values()):
        print(f"[skip] task {tid}: outputs exist")
        return

    # heavy imports only after the cheap checks above
    import pandas as pd
    import sim_lib

    print(f"study={a.study} task={tid}/{len(tasks)} cell={cell.key} reps={r0}..{r1 - 1} "
          f"procs={spec['procs']}", flush=True)
    t0 = time.time()
    rep_rows, leaf_rows, point_rows = [], [], []
    for rep in range(r0, r1):
        r, l, p = sim_lib.run_replicate(cell, rep, spec["procs"], n_test=a.n_test)
        rep_rows += r; leaf_rows += l; point_rows += p
    dt = time.time() - t0

    for key, rows in (("reps", rep_rows), ("leaves", leaf_rows), ("points", point_rows)):
        tmp = paths[key] + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, paths[key])        # atomic: never leaves a half-written file
    print(f"done in {dt:.1f}s ({dt / (r1 - r0):.3f}s/replicate)", flush=True)


if __name__ == "__main__":
    main()
