from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import os
import math
import json
import csv

import numpy as np
import matplotlib.pyplot as plt

from simulation.drone.pybullet_drone_config import PybulletDroneConfig
from controller.drone.configs import DroneDPCConfig
from evaluation.drone.closed_loop_control import run

# -----------------------------
# 1) Define your evaluation grid
# -----------------------------
#NUM_TRAJ_LIST = [80, 90, 100, 110, 120, 130, 140, 150]     # <- adjust as you like
NUM_TRAJ_LIST = [40, 70, 100]
#NUM_TRAJ_LIST = [40]
SAMPLING_LIST = ["contextual", "select_dpc", "random", None]  # <- add/remove methods
#N_RUNS = 10                                   # repeats per combo
N_RUNS = 5
# Optional: a seed per run to help reproducibility if your code supports it
SEEDS = list(range(0, 0 + N_RUNS))

# -----------------------------
# 2) One evaluation of a combo
# -----------------------------
def evaluate_one(num_traj, sampling, seed=None):
    cfg = DroneDPCConfig()
    cfg.NUM_TRAJ = num_traj
    cfg.SAMPLING = sampling
    cfg.SEED = seed

    sim_cfg = PybulletDroneConfig()
    sim_cfg.seed = seed
    sim_cfg.gui = False
    sim_cfg.plot = False
    sim_cfg.plot_ref = False
    sim_cfg.logging = False

    if cfg.SAMPLING == "select_dpc":
        cfg.CONTROL_AFFINE = False
        match cfg.NUM_TRAJ:
            case 40:
                cfg.LAMBDA_G = 1
                cfg.LAMBDA_SIGMA = 10
            case 70:
                cfg.LAMBDA_G = 1
                cfg.LAMBDA_SIGMA = 100
            case 100:
                cfg.LAMBDA_G = 0.1
                cfg.LAMBDA_SIGMA = 1000
    if cfg.SAMPLING == "contextual":
        cfg.CONTROL_AFFINE = True
        match cfg.NUM_TRAJ:
            case 40:
                cfg.LAMBDA_G = 10
                cfg.LAMBDA_SIGMA = 1
            case 70:
                cfg.LAMBDA_G = 1
                cfg.LAMBDA_SIGMA = 10
            case 100:
                cfg.LAMBDA_G = 1
                cfg.LAMBDA_SIGMA = 100
    if cfg.SAMPLING == "random":
        cfg.CONTROL_AFFINE = True
        match cfg.NUM_TRAJ:
            case 40:
                cfg.LAMBDA_G = 100
                cfg.LAMBDA_SIGMA = 10
            case 70:
                cfg.LAMBDA_G = 10
                cfg.LAMBDA_SIGMA = 10
            case 100:
                cfg.LAMBDA_G = 1
                cfg.LAMBDA_SIGMA = 100
    if cfg.SAMPLING == None:
        cfg.CONTROL_AFFINE = True
        cfg.LAMBDA_G = 1
        cfg.LAMBDA_SIGMA = 100

    err, comp_time, condition_values, smin, num_traj = run(sim_config=sim_cfg, planner_config=cfg)

    return {
        "num_traj": num_traj,
        "sampling": sampling,
        "errors": [float(x) for x in err],
        "comp_times": [float(x) for x in comp_time],
        "condition_values": [x for x in condition_values],
        "minimum_singular_values": [x for x in smin],
        "seed": int(seed) if seed is not None else None,
    }

# -----------------------------
# 3) Parallel driver with repeats
# -----------------------------
def run_eval(num_traj_list, sampling_list, n_runs=3, seeds=None, max_workers=None):
    jobs = []
    for sampling in sampling_list:
        if sampling is None:
            # Run n_runs times with ALL trajectories (num_traj=None is our sentinel)
            for r in range(n_runs):
                seed = None if not seeds else seeds[r % len(seeds)]
                jobs.append((None, sampling, seed))
        else:
            # Sweep num_traj for the sampling methods
            for num_traj in num_traj_list:
                for r in range(n_runs):
                    seed = None if not seeds else seeds[r % len(seeds)]
                    jobs.append((num_traj, sampling, seed))

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futmap = {ex.submit(evaluate_one, *job): job for job in jobs}
        total = len(jobs)
        completed = 0
        for fut in as_completed(futmap):
            num_traj, sampling, seed = futmap[fut]
            try:
                res = fut.result()
                errors = np.asarray(res['errors'], dtype=float)
                rmse = float(np.sqrt(np.mean(errors ** 2))) if errors.size else float("nan")
                completed += 1
                print(
                    f"[{completed}/{total}] done: sampling={sampling}, num_traj={num_traj}, seed={seed}")
                print(
                    f"[rmse={rmse:.4f}, mean comp time={np.mean(res['comp_times']):.4f}s], max comp time={np.max(res['comp_times']):.4f}s")
                results.append(res)
            except Exception as e:
                completed += 1
                print(f"[{completed}/{total}] FAILED: sampling={sampling}, num_traj={num_traj}, seed={seed} -> {e}")

    return results

# -----------------------------
# 4) Aggregate mean/std by (sampling, num_traj)
# -----------------------------
def aggregate(results):
    from collections import defaultdict

    # dict[(sampling, num_traj)] -> {"errors": [...], "comp_times": [...]}
    bucket = defaultdict(lambda: {"errors": [], "comp_times": []})

    for r in results:
        key = (r["sampling"], r["num_traj"])
        bucket[key]["errors"].extend(r["errors"])
        bucket[key]["comp_times"].extend(r["comp_times"])

    # turn into a clean list of dicts
    summary = []
    for (sampling, num_traj), vals in sorted(bucket.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        summary.append({
            "sampling": sampling,
            "num_traj": num_traj,
            "errors": vals["errors"],  # concatenated across runs
            "comp_times": vals["comp_times"]  # concatenated across runs
        })
    return summary

# -----------------------------
# 5) Save CSV (raw + summary)
# -----------------------------
def save_results(runs, cfg, out_dir="result", prefix="raw", ext=".jsonl"):
    # figure out next index
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if f.startswith(prefix) and f.endswith(ext)]
    if existing:
        # extract the numbers from filenames like raw12.jsonl
        nums = []
        for f in existing:
            try:
                n = int(f[len(prefix):-len(ext)])
                nums.append(n)
            except ValueError:
                continue
        next_idx = max(nums) + 1 if nums else 0
    else:
        next_idx = 0

    filename = f"{prefix}{next_idx}{ext}"
    path = os.path.join(out_dir, filename)

    # pick only relevant config fields
    meta = {
        "config": {
            "PREDICTION_HORIZON": int(getattr(cfg, "PREDICTION_HORIZON", 15)),
            "INITIALIZATION_HORIZON": int(getattr(cfg, "INITIALIZATION_HORIZON", 5)),
            "LAMBDA_G": float(getattr(cfg, "LAMBDA_G", 0.1)),
        },
        "grid": {
            "NUM_TRAJ_LIST": NUM_TRAJ_LIST,
            "SAMPLING_LIST": SAMPLING_LIST,
            "N_RUNS": N_RUNS,
            "SEEDS": SEEDS,
        },
    }

    obj = {"meta": meta, "runs": runs}

    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

    print(f"Saved results to {path}")
    return path

def save_npz(runs, out_dir="result", prefix="raw", ext=".npz"):
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if f.startswith(prefix) and f.endswith(ext)]
    if existing:
        # extract the numbers from filenames like raw12.npz
        nums = []
        for f in existing:
            try:
                n = int(f[len(prefix):-len(ext)])
                nums.append(n)
            except ValueError:
                continue
        next_idx = max(nums) + 1 if nums else 0
    else:
        next_idx = 0

    filename = f"{prefix}{next_idx}{ext}"
    path = os.path.join(out_dir, filename)

    # Build a dict of arrays
    arrays = {}
    for r in runs:
        key_base = f"{r['sampling']}_{r['num_traj']}_seed{r['seed']}"
        arrays[f"errors_{key_base}"] = np.asarray(r["errors"], dtype=float)
        arrays[f"comp_times_{key_base}"] = np.asarray(r["comp_times"], dtype=float)

    # Save compressed npz
    np.savez_compressed(path, **arrays)
    print(f"Saved arrays to {path}")
    return path

# -----------------------------
# 7) Main
# -----------------------------
if __name__ == "__main__":
    cfg = DroneDPCConfig()
    results = run_eval(NUM_TRAJ_LIST, SAMPLING_LIST, n_runs=N_RUNS, seeds=SEEDS, max_workers=1)

    # Save raw runs (each line is one run with full vectors)
    save_results(results, cfg, f"result/drone/")
    #save_npz(results, f"result/drone/")