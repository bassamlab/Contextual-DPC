from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy

#TODO reimplement evaluation usign run configurations and foces on diferent types of outputs

# 1) Define your search space
PARAM_GRID = {
    "PREDICTION_HORIZON": [15],
    "INITIALIZATION_HORIZON": [5],
    "NUM_TRAJ": [100],
    "LAMBDA_G": [0.01,0.1, 1],
    "SAMPLING": ["contextual"],
}

def combos(param_grid):
    keys = list(param_grid.keys())
    for values in product(*(param_grid[k] for k in keys)):
        yield dict(zip(keys, values))

# 2) One evaluation of a combo — all heavy work is inside the process
def evaluate_one(params):
    from controllers.drone.configs import drone_dpc_config
    # build a fresh config and apply overrides
    cfg = drone_dpc_config()
    cfg.PREDICTION_HORIZON    = params["PREDICTION_HORIZON"]
    cfg.INITIALIZATION_HORIZON = params["INITIALIZATION_HORIZON"]
    cfg.NUM_TRAJ              = params["NUM_TRAJ"]
    cfg.LAMBDA_G              = params["LAMBDA_G"]
    cfg.SAMPLING              = params["SAMPLING"]

    # Optional: keep DTK/DLK; or tweak here per combo if needed
    # cfg.DTK = 0.1; cfg.DLK = 0.1

    # Call your run() with non-GUI, short duration for speed while searching
    from evaluation.drone.closed_loop_control import run, DEFAULT_DRONES, DEFAULT_PHYSICS
    rmse = run(
        drone=DEFAULT_DRONES,
        physics=DEFAULT_PHYSICS,
        gui=False,
        record_video=False,
        plot=False,
        user_debug_gui=False,
        obstacles=False,
        duration_sec=100,        # shorter for search; use longer later
        control_freq_hz=250,   # as you like
        simulation_freq_hz=250,
        config = cfg
    )
    # return a tuple (score_to_maximize, payload). If lower RMSE is better,
    # convert to a score by negation so we can “maximize”.
    score = -rmse
    return score, rmse, params

# 3) Parallel driver
def gridsearch(param_grid, max_workers=None):
    all_results = []
    best = {"score": float("-inf"), "rmse": None, "params": None}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut2params = {ex.submit(evaluate_one, p): p for p in combos(param_grid)}
        for fut in as_completed(fut2params):
            try:
                score, rmse, params = fut.result()
            except Exception as e:
                # keep going even if one config fails
                params = fut2params[fut]
                print(f"Combo failed {params}: {e}")
                continue
            all_results.append({"score": score, "rmse": rmse, "params": params})
            if score > best["score"]:
                best = {"score": score, "rmse": rmse, "params": params}
                print(f"[NEW BEST] RMSE={rmse:.4f} with {params}")
    return best, all_results

if __name__ == "__main__":
    best, all_results = gridsearch(PARAM_GRID, max_workers=4)
    print("\nBest config:", best["params"], "RMSE:", best["rmse"])
    print(all_results)