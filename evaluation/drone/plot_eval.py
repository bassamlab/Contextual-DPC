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
        buckets[key].append(np.asarray(r["errors"], dtype=float))

    pooled = {}
    for (nt, s), arrays in buckets.items():
        if arrays:
            pooled[(nt, s)] = np.concatenate(arrays, axis=0)
        else:
            pooled[(nt, s)] = np.array([], dtype=float)
    return num_traj_values, sampling_order, pooled

def plot_grouped_boxplots(runs, meta,
                          out_png="result/drone/drone_errors_by_numtraj.png",
                          sampling_order=None,
                          showfliers=False):
    """
    Color + B/W-safe grouped boxplots:
    - Color fills (screen-friendly) + hatch patterns (print-friendly).
    - 'select_dpc' is centered on the tick if present; otherwise the group is centered.
    - Single-method groups (e.g., No Sampling at 7480) are centered automatically.
    """
    # Normalize missing sampling entries
    for r in runs:
        if r.get("sampling") is None or r.get("sampling") == "None":
            r["sampling"] = "no_sampling"

    # Preferred legend order
    if sampling_order is None:
        sampling_order = ["contextual", "select_dpc", "random", "no_sampling"]

    # Pool errors per (num_traj, sampling)
    from collections import defaultdict
    import numpy as np
    buckets = defaultdict(list)
    for r in runs:
        key = (int(r["num_traj"]), str(r["sampling"]))
        buckets[key].append(np.asarray(r["errors"], dtype=float))
    pooled = {k: np.concatenate(v) for k, v in buckets.items() if v}

    num_traj_values = sorted({int(r["num_traj"]) for r in runs})

    # --- Styling: colors + hatches (both visible) ---
    color_map = {
        "contextual":  "#1E88E5",  # blue
        "select_dpc":  "#D81B60",  # red/magenta
        "random":      "#FFC107",  # amber
        "no_sampling": "#777777",  # mid gray (keeps hatch visible)
    }
    hatch_map = {
        "contextual":  "///",
        "select_dpc":  "\\\\\\",
        "random":      "xxx",
        "no_sampling": "....",
    }
    display_names = {
        "contextual":  "Contextual",
        "select_dpc":  "Select DPC",
        "random":      "Random",
        "no_sampling": "No Sampling",
    }

    # ---- Build per-group data & positions (center select_dpc) ----
    group_width = 0.5  # total spread per group
    data, positions = [], []
    centers, xticklabels = [], []
    present_samplings = set()
    per_box_samplings = []

    for gi, nt in enumerate(num_traj_values, start=1):
        centers.append(gi)
        xticklabels.append(str(nt))

        # Which samplings exist for this num_traj, respecting global order
        available = [s for s in sampling_order if (nt, s) in pooled]
        if not available:
            continue

        # Put 'select_dpc' in the middle if present
        if "select_dpc" in available:
            mid = len(available) // 2
            ordered = [None] * len(available)
            ordered[mid] = "select_dpc"
            others = [s for s in available if s != "select_dpc"]
            left_idx = list(range(0, mid))[::-1]
            right_idx = list(range(mid + 1, len(available)))
            fill_slots = [i for pair in zip(left_idx, right_idx + [None]*len(left_idx))
                          for i in pair if i is not None]
            for s, slot in zip(others, fill_slots):
                ordered[slot] = s
            for s in others[len(fill_slots):]:
                for j in range(len(ordered)):
                    if ordered[j] is None:
                        ordered[j] = s
        else:
            ordered = available  # centered as a block

        # Centered offsets for this group
        k = len(ordered)
        offsets = [0.0] if k == 1 else np.linspace(-group_width/2, group_width/2, k)

        for idx, s in enumerate(ordered):
            arr = pooled.get((nt, s), np.array([]))
            data.append(arr)
            positions.append(gi + float(offsets[idx]))
            per_box_samplings.append(s)
            present_samplings.add(s)

    # ---- Plot ----
    import os
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    plt.figure(figsize=(max(8, 1.2*len(num_traj_values)), 5))
    plt.rcParams.update({
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
        "legend.title_fontsize": 16,
    })

    # Keep boxes narrow to avoid overlap for variable group sizes
    box_width = 0.12

    bp = plt.boxplot(
        data,
        positions=positions,
        widths=box_width,
        patch_artist=True,
        showfliers=showfliers,
        manage_ticks=False,
        boxprops=dict(color="black", linewidth=1.2),
        whiskerprops=dict(color="black", linewidth=1.0),
        capprops=dict(color="black", linewidth=1.0),
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker="o", markersize=2, markerfacecolor="white", markeredgecolor="black")
    )

    # Apply color fill + hatch pattern; keep edges black so hatches pop in B/W
    for bi, s in enumerate(per_box_samplings):
        box = bp["boxes"][bi]
        box.set_facecolor(color_map.get(s, "#aaaaaa"))
        box.set_edgecolor("black")
        box.set_linewidth(1.2)
        # Hatch overlay (visible even when printed B/W)
        box.set_hatch(hatch_map.get(s, "///"))
        # Ensure hatch is drawn; fill must be True
        box.set_fill(True)

    # Axes labels / ticks
    plt.xticks(range(1, len(num_traj_values) + 1), [str(x) for x in num_traj_values])
    plt.xlabel("Number of trajectories")
    plt.ylabel("Weighted tracking error")
    plt.grid(True, axis="y", alpha=0.35, color="0.85")

    # Legend shows both color and hatch
    legend_handles = [
        Patch(facecolor=color_map.get(s, "#aaaaaa"),
              edgecolor="black",
              hatch=hatch_map.get(s, "///"),
              label=display_names.get(s, s))
        for s in sampling_order if s in present_samplings
    ]
    plt.legend(handles=legend_handles, title="Sampling", loc="upper right")

    plt.tight_layout()
    # Save both color PNG and vector PDF (both are B/W-safe because of hatches)
    plt.savefig(out_png, dpi=300)
    base, ext = os.path.splitext(out_png)
    plt.savefig(base + ".pdf")  # for crisp hatches in print
    plt.close()
    print(f"Saved centered, color + B/W-safe grouped boxplots to: {out_png} and {base+'.pdf'}")

def find_representative_runs(runs):
    """
    Identify which run per configuration (sampling, num_traj)
    is most representative of the median performance.

    Returns:
        dict[(sampling, num_traj)] -> representative_run (the dict from runs)
    """
    # group runs
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["sampling"], int(r["num_traj"]))].append(r)

    representatives = {}

    for key, group in grouped.items():
        # concatenate all errors in this config
        all_errors = np.concatenate([np.asarray(r["errors"]) for r in group])
        pooled_median = np.median(all_errors)

        # compute per-run median error
        run_medians = [np.median(r["errors"]) for r in group]

        # find the run closest to the pooled median
        idx = int(np.argmin(np.abs(np.array(run_medians) - pooled_median)))
        representatives[key] = group[idx]

        s, n = key
        print(
            f"{s:<10} N={n:<3} → representative run: seed={group[idx]['seed']}, "
            f"run median={run_medians[idx]:.4f}, pooled median={pooled_median:.4f}"
        )

    return representatives

def compute_percentiles_and_missrate(
    runs, sampling_time_s=0.04, percentiles=(50, 99, 100)
):
    """
    Compute per-step solve-time percentiles and deadline miss rate.

    Args:
        runs: list of result dicts (each with 'sampling', 'num_traj', 'comp_times')
        sampling_time_s: real-time deadline (seconds)
        percentiles: which percentiles to compute, default=(50, 99, 100)

    Returns:
        dict[(sampling, num_traj)] -> { "p50": ..., "p99": ..., "max": ..., "miss_rate": ... }
    """
    buckets = defaultdict(list)
    for r in runs:
        key = (r["sampling"], int(r["num_traj"]))
        buckets[key].extend(r["comp_times"])

    table = {}
    for key, comp_times in buckets.items():
        arr = np.asarray(comp_times, dtype=float)
        if arr.size == 0:
            continue
        stats = np.percentile(arr, percentiles)
        entry = {f"p{p}": val for p, val in zip(percentiles, stats)}
        # rename 100 → max
        if "p100" in entry:
            entry["max"] = entry.pop("p100")
        # compute deadline miss rate
        entry["miss_rate"] = np.mean(arr > sampling_time_s)
        table[key] = entry
    return table


def latex_table_side_by_side(
    runs,
    sampling_time_s=0.1,
    caption=None,
    label=None,
    samplings=("contextual", "select_dpc", "random"),  # ← choose any subset/order: ("contextual",), ("random","select_dpc"), ("contextual","random","select_dpc"), ...
):
    """
    Generate LaTeX code for a side-by-side percentile table with deadline miss rate.
    Choose which sampling methods to show via `samplings`.

    Example:
        latex_table_side_by_side(runs, samplings=("contextual","random","select_dpc"))
    """
    # compute stats as before
    data = compute_percentiles_and_missrate(runs, sampling_time_s=sampling_time_s)

    # discover Ns that exist in the data (for selected samplings)
    num_traj_values = sorted({n for (s, n) in data.keys() if s in samplings})

    # pretty names (fallback to the raw key if not listed)
    display = {
        "contextual": "Contextual",
        "random": "Random",
        "select_dpc": "Select DPC",
        "no_sampling": "No Sampling",
    }

    caption = caption or "Per-step solve-time percentiles and deadline miss rate (vehicle)."
    label = label or "tab:solve_times_vehicle"

    # Build tabular preamble: 1 "r" column for N_s, then 3 S-columns per sampling (p50, p99, Max)
    group_cols = " S[table-format=3.2] S[table-format=3.2] S[table-format=3.2]"
    tabular_cols = "r" + group_cols * len(samplings)

    # First header row with multicolumns
    # Second header row with p50/p99/Max repeated
    header_first = "    & " + " & ".join([f"\\multicolumn{{3}}{{c}}{{{display.get(s, s)}}}" for s in samplings]) + " \\\\\n"
    # cmidrule ranges: start at column 2; 3 columns per group
    cmidrules = []
    for i in range(len(samplings)):
        start = 2 + 2 * i
        end = start + 2
        cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")
    header_rules = "    " + "".join(cmidrules) + "\n"

    second_header_cells = []
    for _ in samplings:
        second_header_cells.extend(["{p99 [ms]}", "{Max [ms]}"])
    header_second = "    {$N_{\\mathrm{s}}$} & " + " & ".join(second_header_cells) + " \\\\\n"

    # Assemble rows
    rows = []
    for n in num_traj_values:
        row_cells = [f"{n}"]
        for s in samplings:
            vals = data.get((s, n))
            if not vals:
                row_cells.extend(["--", "--", "--"])
            else:
                row_cells.extend([
                    #f"{vals['p50']*1e3:5.2f}",
                    f"{vals['p99']*1e3:5.2f}",
                    f"{vals['max']*1e3:5.2f}",
                ])
        rows.append("    " + " & ".join(row_cells) + " \\\\\n")

    latex_str = (
        "\\begin{table}[t]\n"
        "  \\centering\n"
        f"  \\caption{{{caption}}}\n"
        f"  \\label{{{label}}}\n"
        f"  \\\\begin{{tabular}}{{{tabular_cols}}}\n"
        "    \\toprule\n"
        + header_first
        + header_rules
        + header_second
        + "    \\midrule\n"
        + "".join(rows)
        + "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )

    print(latex_str)
    return latex_str

if __name__ == "__main__":
    # Example usage:
    # python plot_boxplots.py
    # (edit the path below or make it a CLI arg if you prefer)
    json_path = "result/drone/raw15.jsonl"   # <- your saved file from save_results(...)
    meta, runs = load_results(json_path)

    plot_grouped_boxplots(runs, meta, out_png="result/drone/drone_errors_by_numtraj.png", sampling_order=["contextual", "select_dpc", "random", "no_sampling"], showfliers=False)
    latex_table_side_by_side(
        runs,
        sampling_time_s=0.1,
        caption="Per-step solve-time percentiles for the vehicle (milliseconds).",
        label="tab:solve_times_vehicle"
    )
    find_representative_runs(runs)