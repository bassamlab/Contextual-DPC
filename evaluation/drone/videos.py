from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import os
import math
import json
import csv

import numpy as np
import matplotlib.pyplot as plt

# NEW: import pybullet to build video filenames safely if desired (not required at runtime here)
import pybullet as p  # minimal addition

from simulation.drone.pybullet_drone_config import PybulletDroneConfig
from controller.drone.configs import DroneDPCConfig
from evaluation.drone.closed_loop_control import run

# -----------------------------
# 1) Define your evaluation grid
# -----------------------------
NUM_TRAJ_LIST = [40, 70, 100]
SAMPLING_LIST = ["contextual", "select_dpc", "random"]
N_RUNS = 1
SEEDS = [1, 3, 0, 1, 3, 1, 2, 0, 4]

# NEW: define lambda lists
LAMBDA_G_LIST = [10, 1, 100, 1, 1, 10, 1, 0.1, 1]
LAMBDA_SIGMA_LIST = [1, 10, 1, 10, 100, 10, 100, 1000, 100]


# -----------------------------
# Helper: build unique video filenames
# -----------------------------

def _video_filename(num_traj, sampling, seed, out_dir="result/videos"):
    os.makedirs(out_dir, exist_ok=True)
    seed_str = "noseed" if seed is None else f"seed{seed}"
    return os.path.join(out_dir, f"drone_{sampling}_traj{num_traj}_{seed_str}.mp4")

# -----------------------------
# 2) One evaluation of a combo
# -----------------------------

def evaluate_one(num_traj, sampling, seed=None, lambda_sigma=None, lambda_g=None):
    cfg = DroneDPCConfig()
    cfg.NUM_TRAJ = int(num_traj)
    cfg.SAMPLING = str(sampling)
    cfg.SEED = seed

    if lambda_sigma is not None:
        cfg.LAMBDA_SIGMA = lambda_sigma
    if lambda_g is not None:
        cfg.LAMBDA_G = lambda_g
    if cfg.SAMPLING == "select_dpc":
        cfg.CONTROL_AFFINE = False
    else:
        cfg.CONTROL_AFFINE = True

    sim_cfg = PybulletDroneConfig()
    sim_cfg.seed = seed
    sim_cfg.gui = True
    sim_cfg.plot = False
    sim_cfg.plot_ref = True
    sim_cfg.logging = False
    sim_cfg.video_size = (1920, 1088)  # set this to enable offscreen capture
    sim_cfg.video_fps = 60
    

    sim_cfg.video_path = _video_filename(num_traj, sampling, seed)

    err, comp_time, condition_values, smin, num_traj = run(sim_config=sim_cfg, planner_config=cfg)

    return {
        "num_traj": int(num_traj),
        "sampling": str(sampling),
        "errors": [float(x) for x in err],
        "comp_times": [float(x) for x in comp_time],
        "condition_values": [x for x in condition_values],
        "minimum_singular_values": [x for x in smin],
        "lambda_sigma": lambda_sigma,
        "lambda_g": lambda_g,
        "seed": int(seed) if seed is not None else None,
    }

# -----------------------------
# 3) Parallel driver with repeats
# -----------------------------

def run_eval(num_traj_list, sampling_list, n_runs=3, seeds=None, lambda_sigma_list=None, lambda_g_list=None, max_workers=None):
    jobs = []
    for idx, (num_traj, sampling) in enumerate(product(num_traj_list, sampling_list)):
        for r in range(n_runs):
            seed = seeds[idx] if seeds is not None and idx < len(seeds) else None
            lambda_sigma = lambda_sigma_list[idx] if lambda_sigma_list is not None and idx < len(lambda_sigma_list) else None
            lambda_g = lambda_g_list[idx] if lambda_g_list is not None and idx < len(lambda_g_list) else None
            jobs.append((num_traj, sampling, seed, lambda_sigma, lambda_g))

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futmap = {ex.submit(evaluate_one, *job): job for job in jobs}
        total = len(jobs)
        completed = 0
        for fut in as_completed(futmap):
            num_traj, sampling, seed, lambda_sigma, lambda_g = futmap[fut]
            try:
                res = fut.result()
                errors = np.asarray(res["errors"], dtype=float)
                rmse = float(np.sqrt(np.mean(errors ** 2))) if errors.size else float("nan")
                completed += 1
                print(
                    f"[{completed}/{total}] done: sampling={sampling}, num_traj={num_traj}, seed={seed}, lambda_sigma={lambda_sigma}, lambda_g={lambda_g}"
                )
                print(
                    f"[rmse={rmse:.4f}, mean comp time={np.mean(res['comp_times']):.4f}s], max comp time={np.max(res['comp_times']):.4f}s"
                )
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

    bucket = defaultdict(lambda: {"errors": [], "comp_times": []})

    for r in results:
        key = (r["sampling"], r["num_traj"])
        bucket[key]["errors"].extend(r["errors"])
        bucket[key]["comp_times"].extend(r["comp_times"])

    summary = []
    for (sampling, num_traj), vals in sorted(bucket.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        summary.append({
            "sampling": sampling,
            "num_traj": num_traj,
            "errors": vals["errors"],
            "comp_times": vals["comp_times"]
        })
    return summary

# -----------------------------
# 5) Save CSV (raw + summary)
# -----------------------------

def save_results(runs, cfg, out_dir="result", prefix="raw", ext=".jsonl"):
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if f.startswith(prefix) and f.endswith(ext)]
    next_idx = max([int(f[len(prefix):-len(ext)]) for f in existing if f[len(prefix):-len(ext)].isdigit()] or [0]) + 1

    filename = f"{prefix}{next_idx}{ext}"
    path = os.path.join(out_dir, filename)

    meta = {
        "config": {
            "PREDICTION_HORIZON": int(getattr(cfg, "PREDICTION_HORIZON", 15)),
            "INITIALIZATION_HORIZON": int(getattr(cfg, "INITIALIZATION_HORIZON", 5)),
        },
        "grid": {
            "NUM_TRAJ_LIST": NUM_TRAJ_LIST,
            "SAMPLING_LIST": SAMPLING_LIST,
            "N_RUNS": N_RUNS,
            "SEEDS": SEEDS,
            "LAMBDA_SIGMA_LIST": LAMBDA_SIGMA_LIST,
            "LAMBDA_G_LIST": LAMBDA_G_LIST,
        },
    }

    obj = {"meta": meta, "runs": runs}

    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

    print(f"Saved results to {path}")
    return path

# -----------------------------
# 7) Main
# -----------------------------
if __name__ == "__main__":
    cfg = DroneDPCConfig()
    results = run_eval(NUM_TRAJ_LIST, SAMPLING_LIST, n_runs=N_RUNS, seeds=SEEDS, lambda_sigma_list=LAMBDA_SIGMA_LIST, lambda_g_list=LAMBDA_G_LIST, max_workers=1)

    # Save raw runs (each line is one run with full vectors)
    #save_results(results, cfg, f"result/drone/")