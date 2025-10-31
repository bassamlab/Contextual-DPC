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

def plot_grouped_boxplots(runs, meta, out_png="result/vehicle/vehicle_boxplot_errors_by_numtraj.png",
                          sampling_order=None,
                          showfliers=False):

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
    plt.rcParams.update({
        "font.size": 16,  # default text size
        "axes.labelsize": 18,  # x and y labels
        "axes.titlesize": 18,  # title
        "xtick.labelsize": 15,  # x tick labels
        "ytick.labelsize": 15,  # y tick labels
        "legend.fontsize": 15,  # legend text
        "legend.title_fontsize": 16
    })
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
        "contextual": "#1E88E5",  # blue
        "select_dpc":   "#D81B60",  # red (instead of green/orange)
        "random":     "#FFC107",  # yellow
    }
    for si, s in enumerate(sampling_order):
        col = color_map.get(s, "#aaaaaa")
        for bi in range(si, len(bp["boxes"]), k):
            bp["boxes"][bi].set_facecolor(col)
            bp["boxes"][bi].set_edgecolor("black")
            bp["medians"][bi].set_color("black")

    # X ticks
    plt.ylim(0, 1.2)
    plt.xticks(centers, xticklabels)
    plt.xlabel("Number of trajectories")
    plt.ylabel("Weighted tracking error")
    #plt.title("Error distributions by NUM_TRAJ and sampling")

    # Legend
    legend_handles = [Patch(facecolor=color_map[s], edgecolor="black", label=s.capitalize()) for s in sampling_order]
    plt.legend(handles=legend_handles, title="Sampling")

    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved improved grouped boxplots to: {out_png}")

def plot_contraction_grouped(
    runs, meta,
    out_png="result/vehicle/vehicle_boxplot_contraction.png",
    sampling_order=None, showfliers=False,
    step=1, transient=None, eps=1e-3,
    frozen_reference=True
):
    if step is None:
        step = meta.get("grid", {}).get("N", None) or meta.get("N", 5)
        if isinstance(step, (list, tuple)): step = int(step[0])
    if transient is None:
        dt = meta.get("grid", {}).get("dt", None) or meta.get("dt", None)
        transient = int(round(0.5 / dt)) if dt else 0

    if sampling_order is None:
        sampling_order = meta.get("grid", {}).get("SAMPLING_LIST", None)
    if sampling_order is None:
        sampling_order = sorted({str(r["sampling"]) for r in runs})
    num_traj_values = sorted({int(r["num_traj"]) for r in runs})
    k = len(sampling_order); group_width = 0.3
    offsets = np.linspace(-group_width/2, group_width/2, k)

    buckets = defaultdict(list)
    for r in runs:
        if not frozen_reference:
            # N-step contraction using weighted_errors
            e = np.asarray(r["weighted_errors"], dtype=float)
            if e.size >= (transient + step + 1):
                e0 = e[transient:-step]
                e1 = e[transient+step:]
                mask = np.isfinite(e0) & np.isfinite(e1) & (e0 > eps)
                rho = (e1[mask] / e0[mask]) if np.any(mask) else np.array([])
            else:
                rho = np.array([])
        else:
            # Frozen-reference: ||y_{k+1}-r_k|| / ||y_k - r_k||
            y = np.asarray(r.get("measurements", []), dtype=float)
            ref = np.asarray(r.get("references", []), dtype=float)
            if y.size and ref.size and y.shape == ref.shape and y.shape[0] >= (transient + step + 1):
                # build series matching the chosen step (default step=N)
                # numerator uses y[k+step] - r[k]; denominator uses y[k]-r[k]
                if y.ndim == 2:
                    num = np.linalg.norm(y[transient+step:] - ref[transient:-step], axis=1)
                    den = np.linalg.norm(y[transient:-step]   - ref[transient:-step], axis=1)
                else:
                    num = np.abs(y[transient+step:] - ref[transient:-step])
                    den = np.abs(y[transient:-step]   - ref[transient:-step])
                mask = np.isfinite(num) & np.isfinite(den) & (den > eps)
                rho = (num[mask] / den[mask]) if np.any(mask) else np.array([])
            else:
                rho = np.array([])

        buckets[(int(r["num_traj"]), str(r["sampling"]))].append(rho)

    pooled = {k: np.concatenate(v) for k, v in buckets.items() if any(len(x) for x in v)}

    data, positions, centers, xticklabels = [], [], [], []
    for gi, nt in enumerate(num_traj_values, start=1):
        centers.append(gi); xticklabels.append(str(nt))
        for si, s in enumerate(sampling_order):
            data.append(pooled.get((nt, s), np.array([])))
            positions.append(gi + offsets[si])

    plt.figure(figsize=(max(8, 1.2*len(num_traj_values)), 5))
    plt.rcParams.update({"font.size":16,"axes.labelsize":18,"axes.titlesize":18,
                         "xtick.labelsize":15,"ytick.labelsize":15,"legend.fontsize":15,
                         "legend.title_fontsize":16})
    bp = plt.boxplot(data, positions=positions, widths=group_width/(k+1.5),
                     patch_artist=True, showfliers=showfliers, manage_ticks=False)
    cmap = {
        "contextual": "#1E88E5",
        "select_dpc": "#D81B60",
        "random":     "#FFC107",
    }
    for si, s in enumerate(sampling_order):
        col = cmap.get(s, "#aaaaaa")
        for bi in range(si, len(bp["boxes"]), k):
            bp["boxes"][bi].set_facecolor(col); bp["boxes"][bi].set_edgecolor("black")
            bp["medians"][bi].set_color("black")
    vals = np.concatenate([d[np.isfinite(d)] for d in data if d.size]) if any(d.size for d in data) else np.array([1.2])
    ymax = max(1.2, min(2.5, np.percentile(vals, 99)*1.1))
    plt.ylim(0, ymax)
    plt.axhline(1.0, color="k", linestyle=":", linewidth=1.5)
    plt.xticks(centers, xticklabels)
    mode = "frozen" if frozen_reference else f"N={step}"
    plt.xlabel("Number of trajectories ($N_s$)")
    plt.ylabel(f"Contraction $\\rho$ ({mode})")
    legend_handles = [Patch(facecolor=cmap.get(s, "#aaaaaa"), edgecolor="black", label=s.capitalize())
                      for s in sampling_order]
    plt.legend(handles=legend_handles, title="Sampling")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_png, dpi=180); plt.close()
    print(f"Saved contraction grouped boxplots to: {out_png}")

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
        all_errors = np.concatenate([np.asarray(r["weighted_errors"]) for r in group])
        pooled_median = np.median(all_errors)

        # compute per-run median error
        run_medians = [np.median(r["weighted_errors"]) for r in group]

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
    runs, sampling_time_s=0.1, percentiles=(50, 99, 100)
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
        start = 2 + 3 * i
        end = start + 2
        cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")
    header_rules = "    " + "".join(cmidrules) + "\n"

    second_header_cells = []
    for _ in samplings:
        second_header_cells.extend(["{p50 [ms]}", "{p99 [ms]}", "{Max [ms]}"])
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

def plot_comp_times_ecdf(
    runs,
    meta=None,
    out_png="result/vehicle/vehicle_comp_times_ecdf.png",
    sampling_time_s=0.1,
    samplings=("contextual", "select_dpc"),
    use_log_x=True,
):
    """
    Plot ECDFs of per-step computation times for each (sampling, num_traj) config
    on one axes, with a vertical line at the real-time deadline.

    Args:
        runs: list of dicts with keys 'sampling', 'num_traj', 'comp_times'
        meta: (unused; kept for symmetry with your other plot function)
        out_png: output path
        sampling_time_s: real-time deadline in seconds
        samplings: tuple/list of sampling methods to include (order matters)
        use_log_x: if True, use a logarithmic x-axis (ms). Useful for tails.
    """
    # Colors per sampling to match your style
    color_map = {
        "contextual": "#1E88E5",  # blue
        "select_dpc": "#D81B60",  # red
        "random":     "#FFC107",  # yellow
    }

    # Gather available N per selected sampling
    buckets = defaultdict(list)  # (sampling, num_traj) -> list of times
    for r in runs:
        s = str(r["sampling"])
        if s not in samplings:
            continue
        n = int(r["num_traj"])
        buckets[(s, n)].extend(r.get("comp_times", []))

    if not buckets:
        print("No computation times found for the selected samplings.")
        return

    # Sorted unique N values (for consistent styling)
    num_traj_values = sorted({n for (_, n) in buckets.keys()})

    # Line styles per N to distinguish within a color
    linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
    style_for_n = {n: linestyles[i % len(linestyles)] for i, n in enumerate(num_traj_values)}

    # Build ECDF plot
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.figure(figsize=(9, 5.5))
    plt.rcParams.update({
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 13,
        "legend.title_fontsize": 15,
    })

    # Plot each (sampling, N)
    legend_entries = []
    for s in samplings:
        for n in num_traj_values:
            arr = np.asarray(buckets.get((s, n), []), dtype=float)
            if arr.size == 0:
                continue
            x = np.sort(arr) * 1e3  # ms
            y = np.arange(1, x.size + 1) / x.size
            miss = float(np.mean(arr > sampling_time_s))
            lbl = f"{s} (N={n}) – miss {100*miss:.2f}%"
            plt.step(x, y, where="post",
                     color=color_map.get(s, "#aaaaaa"),
                     linestyle=style_for_n[n],
                     linewidth=2.0,
                     label=lbl)

    # Deadline line (in ms)
    deadline_ms = sampling_time_s * 1e3
    plt.axvline(deadline_ms, linestyle=":", linewidth=2.0, color="k")
    plt.text(deadline_ms, 0.02, " deadline", rotation=90, va="bottom", ha="left")

    # Axes/labels
    plt.xlabel("Solve time [ms]")
    plt.ylabel("ECDF")
    if use_log_x:
        plt.xscale("log")
    plt.ylim(0, 1.0)
    plt.grid(True, which="both", axis="both", alpha=0.3)

    # Legend grouped by sampling color and N linestyle
    plt.legend(title="Config (miss above deadline)", ncol=1, frameon=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved computation time ECDF plot to: {out_png}")

if __name__ == "__main__":
    # Example usage:
    # python plot_boxplots.py
    # (edit the path below or make it a CLI arg if you prefer)
    json_path = "result/vehicle/raw62.jsonl"   # <- your saved file from save_results(...)
    meta, runs = load_results(json_path)

    plot_grouped_boxplots(runs, meta)
    plot_contraction_grouped(
        runs, meta)
    plot_comp_times_ecdf(
        runs,
        meta,
        out_png="result/vehicle/vehicle_comp_times_ecdf.png",
        sampling_time_s=0.1,
        samplings=("contextual", "select_dpc", "random"),  # or ("contextual","random","select_dpc")
        use_log_x=True,
    )
    latex_table_side_by_side(
        runs,
        sampling_time_s=0.1,
        caption="Per-step solve-time percentiles for the vehicle (milliseconds).",
        label="tab:solve_times_vehicle"
    )
    find_representative_runs(runs)