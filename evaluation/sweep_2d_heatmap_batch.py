"""
Usage example:
  python evaluation\sweep_2d_heatmap_batch --metric drone0.[LOG-TRAC].tracking.abs_tracking_error
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import List, Optional
import math

# Attempt to import the original script as a module. Adjust import path if necessary.
try:
    import sweep_2d_heatmap as s2h
except Exception as e:
    raise RuntimeError("Failed to import sweep_2d_heatmap module. Make sure sweep_2d_heatmap.py is on PYTHONPATH or next to this script.") from e


def sanitize_token(s: Optional[str], max_len: int = 200) -> str:
    if s is None:
        return ""
    # Replace path separators and problematic chars with hyphen
    out = re.sub(r'[\\/:*?"<>|]+', '-', str(s))
    # Replace whitespace and equals etc
    out = re.sub(r'[\s=,]+', '-', out)
    # Remove remaining non-alnum, keep dot, dash, underscore
    out = re.sub(r'[^A-Za-z0-9._\-+]', '-', out)
    # Collapse repeated hyphens
    out = re.sub(r'-{2,}', '-', out)
    out = out.strip('-_.+')
    if len(out) > max_len:
        out = out[:max_len]
    if out == "":
        return "none"
    return out


def read_overrides_from_multirun_yaml(path: Path) -> List[str]:
    try:
        doc = s2h.yaml.safe_load(path.open("r", encoding="utf-8"))
    except Exception:
        return []
    overrides = []
    try:
        overrides = doc.get("hydra", {}).get("overrides", {}).get("task", []) or []
    except Exception:
        overrides = []
    # ensure string list
    out = [str(o) for o in overrides if o is not None]
    return out


def best_value_str_from_series(best_series) -> str:
    try:
        if best_series is None:
            return "nan"
        v = best_series.get("metric", None)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "nan"
        # Format with a compact representation
        if isinstance(v, (int,)) or (isinstance(v, float) and abs(v) >= 1e-3 and abs(v) < 1e6):
            return f"{v:.4g}"
        else:
            return f"{v:.4g}"
    except Exception:
        return "nan"


def build_output_filename(multirun_dir: Path, param_x: str, param_y: str, metric: str, agg: str,
                          best_val_str: str, overrides: List[str]) -> str:
    metric_simple = sanitize_token(metric, max_len=120)
    p_x = sanitize_token(param_x or "param_x")
    p_y = sanitize_token(param_y or "param_y")
    agg_s = sanitize_token(agg or "agg")
    overrides_joined = "+".join([sanitize_token(o, max_len=80) for o in overrides]) if overrides else ""
    overrides_part = f"__overrides-{overrides_joined}" if overrides_joined else ""
    best_s = sanitize_token(best_val_str)
    fname = f"heatmap__{p_y}_vs_{p_x}__metric-{metric_simple}__agg-{agg_s}__best-{best_s}{overrides_part}.png"
    # make sure filename isn't absurdly long
    if len(fname) > 250:
        fname = fname[:240] + ".png"
    return fname


def process_one_multirun(multirun_dir: Path, args: argparse.Namespace) -> None:
    print(f"\nProcessing multirun directory: {multirun_dir}")

    multirun_yaml = multirun_dir / "multirun.yaml"
    overrides = []
    if multirun_yaml.exists():
        overrides = read_overrides_from_multirun_yaml(multirun_yaml)

    # build dataframe using same helper
    df = s2h.build_dataframe(multirun_dir, args.param_x or "", args.param_y or "", args.metric,
                             file_type=args.file, agg_col_idx=max(0, args.agg_col - 1), agg_field=args.agg_field)
    if df is None or df.empty:
        print(f"  Skipping: no summary files found under {multirun_dir}")
        return

    # Ensure numeric metric and raw string columns as original code does
    df["metric"] = s2h.pd.to_numeric(df["metric"], errors="coerce")
    df["param_x_raw"] = df.get("param_x_raw", df.get("param_x")).apply(lambda v: None if v is None else str(v))
    df["param_y_raw"] = df.get("param_y_raw", df.get("param_y")).apply(lambda v: None if v is None else str(v))

    # Optionally scale
    metric_scale = args.scale
    if metric_scale != 1.0:
        df["metric"] = df["metric"] * metric_scale

    # build pivot
    pivot = s2h.summarize_grid(df, agg=args.agg)
    if pivot is None or pivot.empty:
        print("  Couldn't build pivot grid - trying to find best single run and still saving a text summary.")
        best = s2h.find_best(df)
        beststr = best_value_str_from_series(best)
        # Build filename (no pivot visualization) and write a small JSON summary instead of PNG
        fname = build_output_filename(multirun_dir, args.param_x or "param_x", args.param_y or "param_y",
                                      args.metric, args.agg, beststr, overrides)
        target = multirun_dir / fname
        if target.exists() and not args.overwrite:
            print(f"  Skipping (exists): {target}")
            return
        # Save a tiny JSON with best info (instead of image) so user knows what happened
        try:
            info = {"best_metric": None if best is None else best.get("metric"),
                    "best_path": None if best is None else best.get("path"),
                    "note": "No pivot grid available for heatmap."}
            target_json = str(target.with_suffix(".json"))
            with open(target_json, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
            print(f"  Wrote JSON summary to {target_json}")
        except Exception as e:
            print(f"  Failed to write JSON summary: {e}")
        return

    # area averaged option
    if getattr(args, "area_avg", False):
        pivot = s2h.area_averaged_heatmap(pivot)

    # Determine best single-run metric value for filename
    best = s2h.find_best(df)
    beststr = best_value_str_from_series(best)

    # Build output filename and path
    fname = build_output_filename(multirun_dir, args.param_x or "param_x", args.param_y or "param_y",
                                  args.metric, args.agg, beststr, overrides)
    out_path = multirun_dir / fname

    if out_path.exists() and not args.overwrite:
        print(f"  Skipping (file exists and overwrite is False): {out_path}")
        return

    # Determine x/y ordering from multirun.yaml if available
    param_values_map = {}
    if multirun_yaml.exists():
        try:
            _, param_values_map = s2h.parse_multirun_yaml(multirun_yaml)
        except Exception:
            param_values_map = {}

    x_order = None
    y_order = None
    if param_values_map and args.param_x in param_values_map:
        x_order = [str(v) for v in param_values_map[args.param_x]]
    if param_values_map and args.param_y in param_values_map:
        y_order = [str(v) for v in param_values_map[args.param_y]]

    # Prepare metric label (apply scaling suffix if needed)
    metric_for_label = args.metric
    if args.scale != 1.0:
        # keep consistent with original logic by adding scale suffix
        try:
            import numpy as _np
            power = int(_np.log10(args.scale)) if args.scale != 0 else 0
            if _np.isclose(args.scale, 10 ** power):
                metric_for_label = f"{metric_for_label} (×10^{power})"
            else:
                metric_for_label = f"{metric_for_label} (×{args.scale:g})"
        except Exception:
            metric_for_label = f"{metric_for_label} (×{args.scale:g})"

    # Call original plot_heatmap to save PNG (plot_heatmap closes the figure)
    try:
        s2h.plot_heatmap(pivot, args.param_x or "param_x", args.param_y or "param_y", metric_for_label,
                         x_order=x_order, y_order=y_order, out=out_path, log_color=args.log_color,
                         sci=args.sci, sci_sig=args.sci_sig, sci_limits=(args.sci_limits[0], args.sci_limits[1]),
                         x_numeric=args.x_numeric_sort, y_numeric=args.y_numeric_sort)
        print(f"  Saved heatmap -> {out_path}")
    except Exception as e:
        print(f"  Failed to save heatmap for {multirun_dir}: {e}")


def main():
    p = argparse.ArgumentParser(description="Batch-generate 2D sweep heatmaps for all multirun dirs under a base path.")
    p.add_argument("--base", default="outputs/multirun", help="Base path containing multirun dirs or specific multirun folder.")
    p.add_argument("--param_x", default=None, help="Hyperparameter name to use as X (e.g. train_data).")
    p.add_argument("--param_y", default=None, help="Hyperparameter name to use as Y (e.g. num_traj).")
    p.add_argument("--metric", default="drone0.[LOG-TRAC].tracking.abs_tracking_error",
                   help="Metric to visualize / minimize. This metric's best value will be included in filenames.")
    p.add_argument("--file", choices=["jsonl", "csv"], default="jsonl", help="Which summary file type to prefer.")
    p.add_argument("--agg", choices=["min", "mean", "median"], default="min", help="Agg function if multiple runs per cell")
    p.add_argument("--log_color", action="store_true", help="Use a logarithmic color scale for the heatmap.")
    p.add_argument("--agg_col", type=int, default=2, help="When reading stats-summary-aggregated.csv, pick this CSV column (1-based).")
    p.add_argument("--agg_field", type=str, default="mean", help="When reading stats-summary-aggregated.csv, pick this column name (case-insensitive).")
    p.add_argument("--sci", action="store_true", help="Format axis tick labels and cell annotations using scientific notation.")
    p.add_argument("--sci_sig", type=int, default=4, help="Number of significant digits when formatting annotations in scientific notation.")
    p.add_argument("--sci_limits", nargs=2, type=int, default=[-3, 3], help="Two ints (min max) for scilimits used by matplotlib ticklabel_format (default: -3 3).")
    p.add_argument("--scale", type=float, default=1.0, help="Multiply all metric values by this factor before plotting and finding best run.")
    p.add_argument("--area_avg", action="store_true", help="Use area-averaged heatmap for visualization and minima search.")
    p.add_argument("--x_numeric_sort", action="store_true", help="Strip letters from X axis labels and sort X axis numerically (useful for '10s','100s').")
    p.add_argument("--y_numeric_sort", action="store_true", help="Strip letters from Y axis labels and sort Y axis numerically.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing PNGs. If not set, existing files are skipped.")
    p.add_argument("--limit", type=int, default=0, help="If >0, limit to the first N multirun directories (newest-first).")
    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    candidates = s2h.list_multirun_dirs(base)
    if not candidates:
        print("No multirun directories found under", base)
        return

    if args.limit and args.limit > 0:
        candidates = candidates[:args.limit]

    print(f"Found {len(candidates)} multirun directories under {base}. Starting batch processing...")
    for i, multirun_dir in enumerate(candidates):
        print(f"\n[{i+1}/{len(candidates)}] ", end="")
        process_one_multirun(multirun_dir, args)

    print("\nBatch processing complete.")


if __name__ == "__main__":
    main()