from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import os
import math
import json
import csv

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1) Define your evaluation grid
# -----------------------------
NUM_TRAJ_LIST = [80, 100, 150, 200, 250, 300, 350, 400, 450, 500]     # <- adjust as you like
SAMPLING_LIST = ["contextual", "leverage", "random"]  # <- add/remove methods
N_RUNS = 10                                       # repeats per combo

FIXED_PARAMS = dict(
    PREDICTION_HORIZON=15,
    INITIALIZATION_HORIZON=5,
    LAMBDA_G=0.1,     # pick one fixed value for this eval
)

# Optional: a seed per run to help reproducibility if your code supports it
SEEDS = list(range(10_000, 10_000 + N_RUNS))

# -----------------------------
# 2) One evaluation of a combo
# -----------------------------
def evaluate_one(num_traj, sampling, fixed_params, seed=None):
    # Build a fresh config
    from controllers.drone_dpc.configs import drone_dpc_config
    cfg = drone_dpc_config()
    cfg.PREDICTION_HORIZON     = fixed_params["PREDICTION_HORIZON"]
    cfg.INITIALIZATION_HORIZON = fixed_params["INITIALIZATION_HORIZON"]
    cfg.NUM_TRAJ               = int(num_traj)
    cfg.SAMPLING               = str(sampling)
    cfg.LAMBDA_G               = fixed_params["LAMBDA_G"]

    # If you thread randomness through your codebase, set it here
    # e.g., cfg.SEED = seed
    # and make sure any RNGs read from cfg.SEED.

    from evaluation.drone.closed_loop_control import run, DEFAULT_DRONES, DEFAULT_PHYSICS
    rmse = run(
        drone=DEFAULT_DRONES,
        physics=DEFAULT_PHYSICS,
        gui=False,
        record_video=False,
        plot=False,
        user_debug_gui=False,
        obstacles=False,
        # Your loop-stop will end early when the reference completes one loop.
        # Set a generous cap just in case:
        duration_sec=300,
        control_freq_hz=250,
        simulation_freq_hz=250,
        logging=False,
        config=cfg,
        seed=seed
    )
    return {
        "num_traj": int(num_traj),
        "sampling": str(sampling),
        "rmse": float(rmse),
        "seed": int(seed) if seed is not None else None,
        **fixed_params,
    }

# -----------------------------
# 3) Parallel driver with repeats
# -----------------------------
def run_eval(num_traj_list, sampling_list, fixed_params, n_runs=3, seeds=None, max_workers=None):
    jobs = []
    for num_traj, sampling in product(num_traj_list, sampling_list):
        for r in range(n_runs):
            seed = None if not seeds else seeds[r % len(seeds)]
            jobs.append((num_traj, sampling, fixed_params, seed))

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futmap = {ex.submit(evaluate_one, *job): job for job in jobs}
        for fut in as_completed(futmap):
            num_traj, sampling, _, seed = futmap[fut]
            try:
                res = fut.result()
                print(f"done: sampling={sampling}, num_traj={num_traj}, seed={seed}, rmse={res['rmse']:.4f}")
                results.append(res)
            except Exception as e:
                print(f"FAILED: sampling={sampling}, num_traj={num_traj}, seed={seed} -> {e}")

    return results

# -----------------------------
# 4) Aggregate mean/std by (sampling, num_traj)
# -----------------------------
def aggregate(results):
    # dict[(sampling, num_traj)] -> list of rmses
    bucket = defaultdict(list)
    for r in results:
        bucket[(r["sampling"], r["num_traj"])].append(r["rmse"])

    # summary rows
    summary = []
    for (sampling, num_traj), vals in sorted(bucket.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        arr = np.asarray(vals, dtype=float)
        summary.append({
            "sampling": sampling,
            "num_traj": num_traj,
            "rmse_mean": float(arr.mean()),
            "rmse_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "n": int(arr.size),
        })
    return summary

# -----------------------------
# 5) Save CSV (raw + summary)
# -----------------------------
def save_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

# -----------------------------
# 6) Plot mean ± std vs NUM_TRAJ
# -----------------------------
def plot_summary(summary, out_png="results/eval_rmse_by_numtraj.png"):
    # group by sampling
    by_sampling = defaultdict(list)
    for row in summary:
        by_sampling[row["sampling"]].append(row)
    # sort x by num_traj
    for s in by_sampling:
        by_sampling[s] = sorted(by_sampling[s], key=lambda r: r["num_traj"])

    plt.figure(figsize=(7, 4.5))
    for sampling, rows in by_sampling.items():
        xs = [r["num_traj"] for r in rows]
        ys = [r["rmse_mean"] for r in rows]
        es = [r["rmse_std"] for r in rows]
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=4, label=sampling)

    plt.xlabel("# trajectories used (NUM_TRAJ)")
    plt.ylabel("RMSE (mean ± std)")
    plt.title("Closed-loop RMSE vs. NUM_TRAJ (by sampling method)")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Sampling")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    print(f"Saved plot to: {out_png}")

# -----------------------------
# 7) Main
# -----------------------------
if __name__ == "__main__":
    results = run_eval(NUM_TRAJ_LIST, SAMPLING_LIST, FIXED_PARAMS, n_runs=N_RUNS, seeds=SEEDS, max_workers=4)

    # aggregate
    summary = aggregate(results)

    # save CSVs
    save_csv("results/eval_raw.csv", results,
             ["sampling", "num_traj", "rmse", "seed", *FIXED_PARAMS.keys()])
    save_csv("results/eval_summary.csv", summary,
             ["sampling", "num_traj", "rmse_mean", "rmse_std", "n"])

    # plot
    plot_summary(summary, out_png="results/eval_rmse_by_numtraj.png")