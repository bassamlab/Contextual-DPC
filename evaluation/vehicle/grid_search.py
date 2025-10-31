import numpy as np
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed

from controller.vehicle.configs import vehicle_dpc_config
from evaluation.vehicle.closed_loop_control import run
import copy

from simulation.vehicle.roboracer_config import RoboRacerConfig

# NEW: how many times to evaluate each config
N_RUNS = 1

# 1) Define your search space
PARAM_GRID = {
    "PREDICTION_HORIZON": [10],
    "INITIALIZATION_HORIZON": [5],
    "NUM_TRAJ": [None],
    "LAMBDA_G": [0.01, 0.1, 1],
    "LAMBDA_SIGMA": [0.001, 0.01, 0.1],
    "SAMPLING": [None],
}

def combos(param_grid):
    keys = list(param_grid.keys())
    for values in product(*(param_grid[k] for k in keys)):
        yield dict(zip(keys, values))

# 2) One evaluation of a combo — now averaged over N_RUNS
def evaluate_one(params):
    rmses = []

    for _ in range(N_RUNS):
        # build a fresh config and apply overrides
        sim_cfg = RoboRacerConfig()
        sim_cfg.render_mode = None
        sim_cfg.plot = False
        sim_cfg.plot_ref = False
        sim_cfg.logging = False
        sim_cfg.seed = _

        cfg = vehicle_dpc_config()
        cfg.PREDICTION_HORIZON     = params["PREDICTION_HORIZON"]
        cfg.INITIALIZATION_HORIZON = params["INITIALIZATION_HORIZON"]
        cfg.NUM_TRAJ               = params["NUM_TRAJ"]
        cfg.LAMBDA_G               = params["LAMBDA_G"]
        cfg.LAMBDA_SIGMA           = params["LAMBDA_SIGMA"]
        cfg.SAMPLING               = params["SAMPLING"]
        cfg.SEED = _

        if cfg.SAMPLING == "select_dpc":
            cfg.CONTROL_AFFINE = False

        # Optional: keep DTK/DLK; or tweak here per combo if needed
        # cfg.DTK = 0.1; cfg.DLK = 0.1

        # Call your run() with non-GUI, short duration for speed while searching
        results = run(sim_config=sim_cfg, planner_config=cfg)
        weighted_error = np.asarray(results['weighted_errors'], dtype=float)

        # compute RMSE for this run
        rmse = float(np.sqrt(np.mean(weighted_error ** 2))) if (hasattr(weighted_error, "size") and weighted_error.size) else float("nan")
        rmses.append(rmse)

    # aggregate across runs
    mean_rmse = float(np.nanmean(rmses))
    std_rmse  = float(np.nanstd(rmses))
    score = -mean_rmse  # maximize negative mean RMSE

    # return details in case you want them later
    return score, mean_rmse, std_rmse, rmses, params

# 3) Parallel driver
def gridsearch(param_grid, max_workers=None):
    all_results = []
    best = {"score": float("-inf"), "mean_rmse": None, "std_rmse": None, "params": None}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut2params = {ex.submit(evaluate_one, p): p for p in combos(param_grid)}
        for fut in as_completed(fut2params):
            try:
                score, mean_rmse, std_rmse, rmses, params = fut.result()
            except Exception as e:
                params = fut2params[fut]
                print(f"Combo failed {params}: {e}")
                continue

            all_results.append({
                "score": score,
                "mean_rmse": mean_rmse,
                "std_rmse": std_rmse,
                "rmses": rmses,
                "params": params,
            })

            if score > best["score"]:
                best = {"score": score, "mean_rmse": mean_rmse, "std_rmse": std_rmse, "params": params}

            print(f"Mean RMSE={mean_rmse:.4f} (±{std_rmse:.4f}, N={N_RUNS}) with {params}")

    return best, all_results

if __name__ == "__main__":
    best, all_results = gridsearch(PARAM_GRID, max_workers=1)
    print("\nBest config:", best["params"], f"Mean RMSE: {best['mean_rmse']:.4f} ± {best['std_rmse']:.4f} (N={N_RUNS})")
    print(all_results)