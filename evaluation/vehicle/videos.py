from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import os
import math
import json
import csv

import numpy as np
import matplotlib.pyplot as plt

from controller.vehicle.configs import vehicle_dpc_config
from evaluation.vehicle.closed_loop_control import run
from simulation.vehicle.roboracer_config import RoboRacerConfig

# -----------------------------
# 1) Define your evaluation grid
# -----------------------------
NUM_TRAJ_LIST = [30, 60, 90]
SAMPLING_LIST = ["contextual", "select_dpc", "random"]
N_RUNS = 1
SEEDS = [1, 4, 0, 4, 2, 3, 4, 0, 0]

# --- NEW: build unique video filenames (minimal) ---
def _video_filename(num_traj, sampling, seed, out_dir="result/videos_vehicle"):
    os.makedirs(out_dir, exist_ok=True)
    seed_str = "noseed" if seed is None else f"seed{seed}"
    return os.path.join(out_dir, f"veh_{sampling}_traj{num_traj}_{seed_str}.mp4")

# -----------------------------
# 2) One evaluation of a combo
# -----------------------------
def evaluate_one(num_traj, sampling, cfg=vehicle_dpc_config, sim_cfg=RoboRacerConfig, seed=None):
    cfg.NUM_TRAJ = int(num_traj)
    cfg.SAMPLING = str(sampling)
    cfg.SEED = seed

    # ---- minimal additions ----
    sim_cfg.seed = seed
    sim_cfg.render_mode = "human_fast"     # ask env to give frames (no screen needed)
    sim_cfg.video_path = _video_filename(num_traj, sampling, seed)
    sim_cfg.video_fps = 60                # tweak for speed/size
    # sim_cfg.headless = True             # uncomment if your run() supports SDL headless
    # -----------------------------------

    sim_cfg.plot = False
    sim_cfg.plot_ref = True
    sim_cfg.logging = False

    if cfg.SAMPLING == "select_dpc":
        cfg.CONTROL_AFFINE = False
        match cfg.NUM_TRAJ:
            case 30:
                cfg.LAMBDA_G = 0.001
                cfg.LAMBDA_SIGMA = 0.01
            case 60:
                cfg.LAMBDA_G = 0.01
                cfg.LAMBDA_SIGMA = 0.01
            case 90:
                cfg.LAMBDA_G = 0.01
                cfg.LAMBDA_SIGMA = 0.01
    if cfg.SAMPLING == "contextual":
        cfg.CONTROL_AFFINE = True
        match cfg.NUM_TRAJ:
            case 30:
                cfg.LAMBDA_G = 0.001
                cfg.LAMBDA_SIGMA = 0.001
            case 60:
                cfg.LAMBDA_G = 0.1
                cfg.LAMBDA_SIGMA = 0.01
            case 90:
                cfg.LAMBDA_G = 0.1
                cfg.LAMBDA_SIGMA = 0.1
    if cfg.SAMPLING == "random":
        cfg.CONTROL_AFFINE = True
        match cfg.NUM_TRAJ:
            case 30:
                cfg.LAMBDA_G = 0.001
                cfg.LAMBDA_SIGMA = 0.01
            case 60:
                cfg.LAMBDA_G = 0.1
                cfg.LAMBDA_SIGMA = 0.01
            case 90:
                cfg.LAMBDA_G = 0.1
                cfg.LAMBDA_SIGMA = 0.01
    if cfg.SAMPLING is None:
        cfg.LAMBDA_G = 0.1
        cfg.LAMBDA_SIGMA = 0.01

    results = run(sim_config=sim_cfg, planner_config=cfg)

    return results

# -----------------------------
# 3) Parallel driver with repeats
# -----------------------------
def run_eval(num_traj_list, sampling_list, cfg, sim_cfg, n_runs=3, seeds=None, max_workers=None):
    jobs = [(num_traj, sampling, cfg, sim_cfg, None)
            for num_traj, sampling in product(num_traj_list, sampling_list)
            for _ in range(n_runs)]

    if seeds is not None:
        if len(seeds) != len(jobs):
            raise ValueError(f"Expected {len(jobs)} seeds (one per run), got {len(seeds)}.")
        jobs = [(num_traj, sampling, cfg, sim_cfg, seeds[i]) for i, (num_traj, sampling, cfg, sim_cfg, _) in enumerate(jobs)]
    else:
        rng = np.random.default_rng(0)
        jobs = [(num_traj, sampling, cfg, sim_cfg, int(rng.integers(0, 1e6))) for num_traj, sampling, cfg, sim_cfg, _ in jobs]

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futmap = {ex.submit(evaluate_one, *job): job for job in jobs}
        total = len(jobs)
        completed = 0
        for fut in as_completed(futmap):
            num_traj, sampling, cfg, sim_cfg, seed = futmap[fut]
            try:
                res = fut.result()
                errors = np.asarray(res['weighted_errors'], dtype=float)
                rmse = float(np.sqrt(np.mean(errors ** 2))) if errors.size else float("nan")
                completed += 1
                print(f"[{completed}/{total}] done: sampling={sampling}, num_traj={num_traj}, seed={seed}")
                print(f"[rmse={rmse:.4f}, laptime={res['laptime']:.2f}, "
                      f"mean comp time={np.mean(res['comp_times']):.4f}s], "
                      f"max comp time={np.max(res['comp_times']):.4f}s")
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
def save_results(runs, cfg, sim_cfg, out_dir="result", prefix="raw", ext=".jsonl"):
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if f.startswith(prefix) and f.endswith(ext)]
    if existing:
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

    meta = {
        "config": {
            "PREDICTION_HORIZON": int(getattr(cfg, "PREDICTION_HORIZON", cfg.PREDICTION_HORIZON)),
            "INITIALIZATION_HORIZON": int(getattr(cfg, "INITIALIZATION_HORIZON", cfg.INITIALIZATION_HORIZON)),
            "LAMBDA_G": float(getattr(cfg, "LAMBDA_G", cfg.LAMBDA_G)),
            "LAMBDA_SIGMA": float(getattr(cfg, "LAMBDA_SIGMA", cfg.LAMBDA_SIGMA)),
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

    arrays = {}
    for r in runs:
        key_base = f"{r['sampling']}_{r['num_traj']}_seed{r['seed']}"
        arrays[f"errors_{key_base}"] = np.asarray(r["errors"], dtype=float)
        arrays[f"comp_times_{key_base}"] = np.asarray(r["comp_times"], dtype=float)

    np.savez_compressed(path, **arrays)
    print(f"Saved arrays to {path}")
    return path

# -----------------------------
# 7) Main
# -----------------------------
if __name__ == "__main__":
    sim_cfg = RoboRacerConfig()
    cfg = vehicle_dpc_config()
    results = run_eval(NUM_TRAJ_LIST, SAMPLING_LIST, cfg, sim_cfg, n_runs=N_RUNS, seeds=SEEDS, max_workers=1)
    save_results(results, cfg, sim_cfg, f"result/vehicle/")
    # save_npz(results, f"result/vehicle/")