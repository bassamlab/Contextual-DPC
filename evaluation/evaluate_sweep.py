"""
sweep_visualize.py

Search a hyperparameter sweep outputs folder for per-run summary files (stats-summary.jsonl or stats-summary.csv),
extract two hyperparameters from run folder names, build a 2D grid of a chosen metric (e.g. 'mean_position_error'),
plot a heatmap and report the best (lowest) value and the run path that produced it.

Example usage:
    python sweep_visualize.py \
        --base outputs/multirun/2025-10-28_17-04-01 \
        --param_x lambda_g --param_y lambda_sigma \
        --metric mean_position_error \
        --file jsonl \
        --agg min \
        --out sweep_result.png

Notes:
- The script looks recursively under --base for files named 'stats-summary.jsonl' (preferred) or
  'stats-summary.csv' depending on --file.
- It parses hyperparameters from directory names that contain "key=value" pairs joined by underscores,
  e.g. "lambda_g=0.01_lambda_sigma=0.01".
- If multiple runs exist for the same (param_x, param_y) pair, aggregation (--agg) chooses how to combine
  multiple metric values for a cell; default is 'min' (you asked for lowest error).
- Saves a PNG heatmap and prints the best run details.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False


def find_summary_files(base: Path, file_type: str = "jsonl"):
    """
    Recursively find stats-summary.{jsonl,csv} files under base.
    Returns list of Path objects.
    """
    patterns = {
        "jsonl": "stats-summary.jsonl",
        "csv": "stats-summary.csv"
    }
    if file_type not in patterns:
        raise ValueError("file_type must be 'jsonl' or 'csv'")
    files = list(base.rglob(patterns[file_type]))
    return files


def read_last_jsonl(path: Path) -> Optional[Dict[str, Any]]:
    """
    Read the last non-empty JSON line from a .jsonl file and return parsed dict.
    """
    last = None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                last = line
    except Exception:
        return None
    if last is None:
        return None
    try:
        return json.loads(last)
    except Exception:
        return None


def read_last_csv(path: Path) -> Optional[Dict[str, Any]]:
    """
    Read the last row of a csv file into a dict (pandas used if available).
    """
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        row = df.iloc[-1].to_dict()
        # convert numpy types to python native for consistency
        return {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
    except Exception:
        # fallback manual streaming
        try:
            with path.open("r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
                if len(lines) < 2:
                    return None
                import csv as _csv
                reader = _csv.DictReader(lines)
                rows = list(reader)
                if not rows:
                    return None
                return rows[-1]
        except Exception:
            return None


def parse_params_from_path(path: Path) -> Dict[str, str]:
    """
    Try to extract key=value pairs from the path components.
    Looks for components that contain '=' and '_' (e.g. "lambda_g=0.01_lambda_sigma=0.01"),
    or components that individually look like "key=val".
    Returns a dict mapping key -> string value.
    """
    params: Dict[str, str] = {}
    for part in path.parts[::-1]:  # iterate from leaf upward (so we prefer param folder near file)
        if "=" in part:
            # two possibilities:
            # - parts like "k1=1_k2=2"
            # - parts like "k1=1" (single pair)
            pieces = part.split("_")
            any_valid = False
            for piece in pieces:
                if "=" in piece:
                    k, v = piece.split("=", 1)
                    k = k.strip()
                    v = v.strip()
                    if k:
                        params[k] = v
                        any_valid = True
            if any_valid:
                # keep collecting as we go up, but allow earlier (closer to root) to provide additional keys
                # continue scanning other path components in case some param keys are in different components
                continue
    return params


def try_numeric(s: Any):
    """
    Convert string-like to float/int when possible, else return original.
    """
    if s is None:
        return None
    if isinstance(s, (int, float, np.floating, np.integer)):
        return float(s)
    try:
        s_str = str(s)
        if s_str.lower() in ("nan", "none", ""):
            return None
        if "." in s_str or "e" in s_str.lower():
            return float(s_str)
        else:
            iv = int(s_str)
            return iv
    except Exception:
        try:
            return float(s_str)
        except Exception:
            return s


def build_dataframe(base: Path, param_x: str, param_y: str, metric: str, file_type: str = "jsonl"):
    """
    Walk base, find summary files, extract param_x/param_y and metric into a DataFrame.
    """
    files = find_summary_files(base, file_type=file_type)
    rows = []
    for f in files:
        if file_type == "jsonl":
            rec = read_last_jsonl(f)
        else:
            rec = read_last_csv(f)
        if not rec:
            continue
        params = parse_params_from_path(f.parent)  # look at the folder containing stats/
        # some users might have saved metadata in the summary itself; prefer explicit fields if present
        # (e.g., many frameworks include hyperparams in summary file)
        # update params with any keys present in rec that look like hyperparams (key=val), but don't overwrite parsed params
        # we only use param_x/param_y explicitly so it's fine
        # extract param_x and param_y values
        valx = None
        valy = None
        if param_x in params:
            valx = try_numeric(params[param_x])
        elif param_x in rec:
            valx = try_numeric(rec[param_x])

        if param_y in params:
            valy = try_numeric(params[param_y])
        elif param_y in rec:
            valy = try_numeric(rec[param_y])

        # metric may be absent in the summary; try fallback keys if user is sweeping by final_position_error etc.
        metric_val = None
        if metric in rec:
            metric_val = try_numeric(rec[metric])
        else:
            # try common alternatives: last values under 'final_*' or 'mean_*'
            metric_val = None

        rows.append({
            "path": str(f),
            "param_x": valx,
            "param_y": valy,
            "metric": metric_val,
            **{k: v for k, v in rec.items()}  # include all summary entries if needed later
        })

    df = pd.DataFrame(rows)
    # Filter-out rows missing required params or metric (we'll keep them but warn)
    return df


def summarize_grid(df: pd.DataFrame, agg: str = "min"):
    """
    Aggregate multiple runs for same (param_x, param_y) cell.
    agg: 'min' | 'mean' | 'median'
    """
    if df.empty:
        return df, None
    valid = df.dropna(subset=["param_x", "param_y", "metric"])
    if valid.empty:
        return df, None
    if agg == "min":
        grouped = valid.groupby(["param_y", "param_x"])["metric"].min().reset_index()
    elif agg == "mean":
        grouped = valid.groupby(["param_y", "param_x"])["metric"].mean().reset_index()
    elif agg == "median":
        grouped = valid.groupby(["param_y", "param_x"])["metric"].median().reset_index()
    else:
        raise ValueError("agg must be one of 'min', 'mean', 'median'")
    pivot = grouped.pivot(index="param_y", columns="param_x", values="metric")
    return df, pivot


def plot_heatmap(pivot: pd.DataFrame, param_x: str, param_y: str, metric: str, out: Optional[Path] = None):
    """
    Plot the pivot table as a heatmap. Missing values are masked.
    """
    if pivot is None or pivot.empty:
        print("No pivot data to plot.")
        return None

    fig, ax = plt.subplots(figsize=(10, 8))
    # sort numeric axes if possible
    try:
        # pivot.index and pivot.columns could be numeric types already
        x_vals = list(pivot.columns)
        y_vals = list(pivot.index)
        # seaborn heatmap likes data as matrix with rows corresponding to y (index) in order
        data = pivot.values
        if _HAS_SEABORN:
            # mask NaNs
            mask = np.isnan(data)
            sns.heatmap(data, mask=mask, ax=ax, cmap="viridis", cbar_kws={"label": metric},
                        xticklabels=[str(x) for x in x_vals], yticklabels=[str(y) for y in y_vals],
                        annot=True, fmt=".4g")
        else:
            im = ax.imshow(data, aspect='auto', origin='lower', cmap="viridis")
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label(metric)
            ax.set_xticks(np.arange(len(x_vals)))
            ax.set_yticks(np.arange(len(y_vals)))
            ax.set_xticklabels([str(x) for x in x_vals], rotation=45, ha="right")
            ax.set_yticklabels([str(y) for y in y_vals])
            # annotate numeric cells
            for i in range(len(y_vals)):
                for j in range(len(x_vals)):
                    val = data[i, j]
                    if not (isinstance(val, float) and np.isnan(val)):
                        ax.text(j, i, f"{val:.4g}", ha="center", va="center", color="w", fontsize=8)
        ax.set_xlabel(param_x)
        ax.set_ylabel(param_y)
        ax.set_title(f"{metric}: {param_y} vs {param_x}")
        fig.tight_layout()
    except Exception as e:
        print("Plotting failed:", e)
        return None

    if out:
        fig.savefig(str(out), dpi=200)
        print(f"Saved heatmap to {out}")
    else:
        plt.show()
    plt.close(fig)
    return fig


def find_best(df: pd.DataFrame) -> Optional[pd.Series]:
    """
    Return the row (from original df) corresponding to the best (lowest) metric value.
    """
    if df.empty:
        return None
    valid = df.dropna(subset=["metric"])
    if valid.empty:
        return None
    idx = valid["metric"].idxmin()
    return valid.loc[idx]


def main():
    p = argparse.ArgumentParser(description="Visualize 2D hyperparameter sweep and return best (lowest) metric.")
    p.add_argument("--base", required=True, help="Base sweep folder (e.g. outputs/multirun/DATE_TIME)")
    p.add_argument("--param_x", required=True, help="Hyperparameter name to use as X (e.g. lambda_g)")
    p.add_argument("--param_y", required=True, help="Hyperparameter name to use as Y (e.g. lambda_sigma)")
    p.add_argument("--metric", default="mean_position_error", help="Metric name to visualize / minimize (default: mean_position_error)")
    p.add_argument("--file", choices=["jsonl", "csv"], default="jsonl", help="Which summary file type to read (jsonl preferred)")
    p.add_argument("--agg", choices=["min", "mean", "median"], default="min", help="Agg function if multiple runs per cell (default: min)")
    p.add_argument("--out", default=None, help="Output image file path for heatmap (PNG). If omitted, opens plot window.")
    p.add_argument("--save-csv", default=None, help="Optional path to save aggregated CSV of grid cells.")
    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    df = build_dataframe(base, args.param_x, args.param_y, args.metric, file_type=args.file)
    if df.empty:
        print("No summary files found under base path.")
        return

    # make sure metric column is numeric (coerce invalid to NaN)
    df["metric"] = pd.to_numeric(df["metric"], errors="coerce")

    # If param_x/param_y are strings, try to cast to numeric if possible for sorting/pivoting.
    df["param_x"] = df["param_x"].apply(try_numeric)
    df["param_y"] = df["param_y"].apply(try_numeric)

    orig_count = len(df)
    df_valid = df.dropna(subset=["param_x", "param_y", "metric"])
    dropped = orig_count - len(df_valid)
    if dropped > 0:
        print(f"Warning: {dropped} runs missing param_x/param_y/metric were ignored for grid aggregation; they are still in the detailed df.")

    df_all = df  # keep full df for returning best run details
    df, pivot = summarize_grid(df_all, agg=args.agg)
    if pivot is None or pivot.empty:
        print("Couldn't build pivot grid - not enough valid data for param_x/param_y/metric.")
        print("Found rows (first 10):")
        print(df_all.head(10))
        return

    # sort index and columns if numeric
    try:
        pivot = pivot.reindex(sorted(pivot.index), axis=0)
    except Exception:
        pass
    try:
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)
    except Exception:
        pass

    out_path = Path(args.out) if args.out else None
    fig = plot_heatmap(pivot, args.param_x, args.param_y, args.metric, out=out_path)

    # Save aggregated grid as csv if requested
    if args.save_csv:
        csv_out = Path(args.save_csv)
        pivot.to_csv(csv_out)
        print(f"Wrote aggregated grid CSV to {csv_out}")

    # find best run (lowest metric) across raw rows (not aggregated)
    best = find_best(df_all)
    if best is None:
        print("No best run found (no numeric metric values).")
        return

    print("\nBest run (lowest metric) FOUND:")
    print(f"  metric ({args.metric}) = {best['metric']}")
    print(f"  summary file = {best['path']}")
    # print parsed params if present
    print(f"  parsed {args.param_x} = {best.get('param_x')}, parsed {args.param_y} = {best.get('param_y')}")
    print("\nYou can inspect the JSON/CSV summary to see other recorded fields.")

    # Also print full contents of the summary file row (if present in df All)
    try:
        # we stored summary fields as extra columns too (when reading jsonl/csv)
        keys = [k for k in best.index if k not in ("path", "param_x", "param_y", "metric")]
        if keys:
            print("\nOther summary fields (sample):")
            for k in keys[:20]:
                print(f"  {k}: {best[k]}")
    except Exception:
        pass


if __name__ == "__main__":
    main()