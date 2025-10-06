import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.patches import Patch

def load_results(path):
    with open(path, "r") as f:
        data = json.load(f)
    meta = data.get("meta", {})
    runs = data.get("runs", [])
    return meta, runs

def load_npz(path):
    npz = np.load(path)
    runs = []
    for key in npz.files:
        if key.startswith("errors_"):
            # key pattern: errors_{sampling}_{num_traj}_seed{seed}
            _, sampling, num_traj, seed_str = key.split("_")
            num_traj = int(num_traj)
            seed = int(seed_str.replace("seed", ""))
            errors = npz[key]
            comp_times = npz[f"comp_times_{sampling}_{num_traj}_seed{seed}"]
            runs.append({
                "sampling": sampling,
                "num_traj": num_traj,
                "seed": seed,
                "errors": errors.tolist(),
                "comp_times": comp_times.tolist(),
            })
    return runs

def pooled_errors_by_config(runs, sampling_order=None):
    """
    Returns:
      num_traj_values: sorted list of distinct NUM_TRAJ values
      sampling_order: order of sampling methods to plot
      pooled: dict[(num_traj, sampling)] -> 1D numpy array of concatenated errors across runs
    """
    # discover sets
    num_traj_values = sorted({int(r["num_traj"]) for r in runs})
    if sampling_order is None:
        sampling_order = sorted({str(r["sampling"]) for r in runs})

    # pool errors per (num_traj, sampling)
    buckets = defaultdict(list)
    for r in runs:
        key = (int(r["num_traj"]), str(r["sampling"]))
        # concatenate per-timestep errors across runs
        buckets[key].append(np.asarray(r["weighted_errors"], dtype=float))

    pooled = {}
    for (nt, s), arrays in buckets.items():
        if arrays:
            pooled[(nt, s)] = np.concatenate(arrays, axis=0)
        else:
            pooled[(nt, s)] = np.array([], dtype=float)
    return num_traj_values, sampling_order, pooled

def plot_grouped_boxplots(json_path,
                          out_png="result/vehicle_boxplot_errors_by_numtraj.png",
                          sampling_order=None,
                          showfliers=False):
    with open(json_path, "r") as f:
        data = json.load(f)
    runs = data["runs"]
    meta = data.get("meta", {})

    if sampling_order is None:
        sampling_order = meta.get("grid", {}).get("SAMPLING_LIST", None)
    if sampling_order is None:
        sampling_order = sorted({r["sampling"] for r in runs})

    num_traj_values = sorted({int(r["num_traj"]) for r in runs})

    # Pool errors
    buckets = defaultdict(list)
    for r in runs:
        buckets[(int(r["num_traj"]), str(r["sampling"]))].append(np.asarray(r["weighted_errors"], dtype=float))
    pooled = {k: np.concatenate(v) for k, v in buckets.items() if v}

    # Parameters
    k = len(sampling_order)
    group_width = 0.3   # smaller -> boxes sit closer
    offsets = np.linspace(-group_width/2, group_width/2, k)

    data = []
    positions = []
    centers = []
    xticklabels = []

    for gi, nt in enumerate(num_traj_values, start=1):
        centers.append(gi)
        xticklabels.append(str(nt))
        for si, s in enumerate(sampling_order):
            arr = pooled.get((nt, s), np.array([]))
            data.append(arr)
            positions.append(gi + offsets[si])

    # Plot
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.figure(figsize=(max(8, 1.2*len(num_traj_values)), 5))
    bp = plt.boxplot(
        data,
        positions=positions,
        widths=group_width/(k+1.5),
        patch_artist=True,
        showfliers=showfliers,
        manage_ticks=False,
    )

    # Custom colors
    color_map = {
        "contextual": "#1f77b4",  # blue
        "leverage":   "#d62728",  # red (instead of green/orange)
        "random":     "#2ca02c",  # green
    }
    for si, s in enumerate(sampling_order):
        col = color_map.get(s, "#aaaaaa")
        for bi in range(si, len(bp["boxes"]), k):
            bp["boxes"][bi].set_facecolor(col)
            bp["boxes"][bi].set_edgecolor("black")
            bp["medians"][bi].set_color("black")

    # X ticks
    # plt.ylim(0, 0.5)
    plt.xticks(centers, xticklabels)
    plt.xlabel("Number of trajectories")
    plt.ylabel("Cumulative error")
    #plt.title("Error distributions by NUM_TRAJ and sampling")

    # Legend
    legend_handles = [Patch(facecolor=color_map[s], edgecolor="black", label=s) for s in sampling_order]
    plt.legend(handles=legend_handles, title="Sampling")

    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved improved grouped boxplots to: {out_png}")

if __name__ == "__main__":
    # Example usage:
    # python plot_boxplots.py
    # (edit the path below or make it a CLI arg if you prefer)
    json_path = "result/vehicle/raw25.jsonl"   # <- your saved file from save_results(...)
    plot_grouped_boxplots(json_path, out_png="result/vehicle/vehicle_errors_by_numtraj.png")