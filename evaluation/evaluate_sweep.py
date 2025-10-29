"""
sweep_visualize.py

Improved sweep visualizer with robust parameter detection and fallback behavior.

Changes vs previous version:
- More robust extraction of param key/value pairs from run folder names.
- Automatic detection of the two most varying parameters when the user doesn't provide both.
- If user provides param_x/param_y but many runs miss those parsed values, the script will try
  to extract parameter values from other sources (folder names, summary fields, or suffix matches).
- Better logging / warnings so you can see why some runs were ignored.
- Optional scientific notation for axis tick labels and cell annotations (enabled with --sci).

Usage examples (same as before). See --help for options.
python evaluation/evaluate_sweep.py --base outputs/multirun/2025-10-29_10-51-13 --param_x lambda_g --param_y lambda_sigma --metric drone0.[LOG-TRAC].tracking.abs_tracking_error --log_color --sci
"""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from matplotlib.colors import LogNorm, SymLogNorm

try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False


# -----------------------
# Helpers: file discovery
# -----------------------
def find_multirun_yaml(start: Path) -> Optional[Path]:
    for p in [start, *start.parents]:
        candidate = p / "multirun.yaml"
        if candidate.exists():
            return candidate
    return None


def find_summary_files(base: Path, file_type: str = "jsonl") -> List[Path]:
    """
    Find summary files. Supports:
      - stats-summary.jsonl
      - stats-summary.csv
      - stats-summary-aggregated.csv  (new format)
    The file_type parameter still prefers jsonl or csv, but aggregated files are always considered.
    """
    patterns = []
    if file_type == "jsonl":
        patterns.append("*/stats/stats-summary.jsonl")
    elif file_type == "csv":
        patterns.append("*/stats/stats-summary.csv")
    # aggregated CSV may exist regardless of file_type; include it
    patterns.append("*/stats/stats-summary-aggregated.csv")

    # also include the other patterns as fallback so users who pass csv/jsonl don't miss anything
    if file_type != "jsonl":
        patterns.append("*/stats/stats-summary.jsonl")
    if file_type != "csv":
        patterns.append("*/stats/stats-summary.csv")

    found = []
    for pat in patterns:
        found.extend(list(base.rglob(pat)))
    # deduplicate preserving order
    seen = set()
    unique = []
    for p in found:
        if p not in seen:
            unique.append(p)
            seen.add(p)
    return unique


# -----------------------
# Parse helpers
# -----------------------
FOLDER_KV_RE = re.compile(r'([A-Za-z0-9_.\-]+)=([^_\/]+)')  # matches key=value in folder names


def parse_params_from_path(path: Path) -> Dict[str, str]:
    """
    Extract all key=value pairs from path components (closest to leaf first).
    Example folder: lambda_g=0.01_lambda_sigma=0.01 -> {'lambda_g': '0.01', 'lambda_sigma': '0.01'}
    """
    params: Dict[str, str] = {}
    for part in reversed(path.parts):
        for m in FOLDER_KV_RE.finditer(part):
            k, v = m.group(1), m.group(2)
            params[k] = v
    return params


def try_numeric(s: Any):
    if s is None:
        return None
    if isinstance(s, (int, float, np.floating, np.integer)):
        return float(s)
    try:
        s_str = str(s)
        if s_str.lower() in ("nan", "none", ""):
            return None
        # prefer float when decimal or scientific notation present
        if re.search(r'[\.eE]', s_str):
            return float(s_str)
        # otherwise try int
        return int(s_str)
    except Exception:
        try:
            return float(s_str)
        except Exception:
            return s


def read_last_jsonl(path: Path) -> Optional[Dict[str, Any]]:
    last = None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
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
    Read a conventional stats-summary.csv which is a single-row summary. Return dict of column->value for last row.
    """
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        row = df.iloc[-1].to_dict()
        return {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
    except Exception:
        return None


def read_aggregated_csv(path: Path, agg_col_idx: int = 1) -> Optional[Dict[str, Any]]:
    """
    Parse stats-summary-aggregated.csv which has no header, each row:
      metric_name, val0, val1, val2, ...
    We pick the column at agg_col_idx if it exists and return mapping metric_name -> value (or None).
    agg_col_idx is 0-based; default 1 corresponds to the second CSV column (commonly the mean).
    """
    try:
        # Read without header, preserve strings so we can parse 'None' etc.
        df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    except Exception as e:
        print(f"Failed to read aggregated CSV {path}: {e}")
        return None

    out: Dict[str, Any] = {}
    for idx, row in df.iterrows():
        if len(row) == 0:
            continue
        name = str(row.iloc[0]).strip()
        # skip empty metric names
        if name == "":
            continue
        value = None
        try:
            if agg_col_idx < len(row):
                candidate = str(row.iloc[agg_col_idx]).strip()
                val = try_numeric(candidate)
                value = val
            else:
                # scan for the first numeric / non-empty column after the name
                for j in range(1, len(row)):
                    cand = str(row.iloc[j]).strip()
                    if cand.lower() not in ("", "none", "nan"):
                        val = try_numeric(cand)
                        value = val
                        break
        except Exception:
            value = None

        out[name] = value
    return out


# -----------------------
# Multirun YAML parsing
# -----------------------
def parse_multirun_yaml(path: Path) -> Tuple[List[str], Dict[str, List[Any]]]:
    with path.open("r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    ordered: List[str] = []
    values: Dict[str, List[Any]] = {}

    # try subdir template first (preserves display order)
    subdir = None
    try:
        subdir = doc.get("hydra", {}).get("sweep", {}).get("subdir")
    except Exception:
        subdir = None

    if isinstance(subdir, str):
        # find left= ${...} pairs
        pairs = re.findall(r'([^_=\/\s]+)=\$\{([^}]+)\}', subdir)
        for left, inside in pairs:
            inside_key = inside.split(".")[-1]
            ordered.append(left if left else inside_key)

    # parse overrides.task for sweep values
    try:
        overrides = doc.get("hydra", {}).get("overrides", {}).get("task", []) or []
    except Exception:
        overrides = []

    for o in overrides:
        if not isinstance(o, str) or "=" not in o:
            continue
        left, right = o.split("=", 1)
        param_name = left.split(".")[-1].strip()
        vals = [it.strip() for it in right.split(",") if it.strip() != ""]
        if vals:
            values[param_name] = vals
        if param_name not in ordered:
            ordered.append(param_name)

    return ordered, values


# -----------------------
# Auto-detect varying params
# -----------------------
def detect_top_varying_params(base: Path, file_type: str = "jsonl", top_k: int = 2) -> List[str]:
    """
    Scan run folders under base for key=value pairs and return the top_k keys
    with the largest number of unique values (i.e., likely swept params).
    """
    files = find_summary_files(base, file_type=file_type)
    if not files:
        return []
    all_params: Dict[str, set] = {}
    for f in files:
        # parent of stats is usually the run folder
        p = f.parent.parent  # stats/ -> run folder
        parsed = parse_params_from_path(p)
        for k, v in parsed.items():
            all_params.setdefault(k, set()).add(v)
    # produce counts
    counts = {k: len(vs) for k, vs in all_params.items()}
    if not counts:
        return []
    # sort by descending unique value count
    sorted_keys = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)
    return sorted_keys[:top_k]


# -----------------------
# Build DataFrame (robust)
# -----------------------
def find_key_in_record(rec: Dict[str, Any], key: str) -> Optional[Any]:
    """
    Try to find a matching key in the record for requested param name.
    - Exact match
    - Suffix match (e.g., 'controller.lambda_g' -> 'lambda_g')
    - Case-insensitive match
    """
    if key in rec:
        return rec[key]
    # suffix match
    for k in rec:
        if isinstance(k, str) and k.split(".")[-1] == key:
            return rec[k]
    # case-insensitive
    for k in rec:
        if isinstance(k, str) and k.lower() == key.lower():
            return rec[k]
    return None


def build_dataframe(base: Path, param_x: str, param_y: str, metric: str, file_type: str = "jsonl", agg_col_idx: int = 1) -> pd.DataFrame:
    files = find_summary_files(base, file_type=file_type)
    rows = []
    for f in files:
        rec: Optional[Dict[str, Any]] = None
        # choose reader based on filename / extension
        fname = f.name.lower()
        if "stats-summary-aggregated.csv" in fname:
            agg_map = read_aggregated_csv(f, agg_col_idx=agg_col_idx)
            if agg_map is None:
                continue
            # convert aggregated map into a record-like dict where metric names are keys
            rec = agg_map
        elif fname.endswith(".jsonl"):
            rec = read_last_jsonl(f)
        else:
            # treat as conventional CSV summary
            rec = read_last_csv(f)

        if not rec:
            continue
        run_folder = f.parent.parent  # stats/ -> run folder
        params_from_path = parse_params_from_path(run_folder)
        # try several strategies to get param_x / param_y:
        def extract_param(name: str):
            if not name:
                return None
            # 1) from folder parse
            if name in params_from_path:
                return try_numeric(params_from_path[name])
            # 2) from record by exact/suffix match
            v = find_key_in_record(rec, name)
            if v is not None:
                return try_numeric(v)
            # 3) sometimes param appears in folder with different short name, try fuzzy: search for keys that endwith name
            for k, kv in params_from_path.items():
                if k.endswith(name):
                    return try_numeric(kv)
            # 4) last resort: scan all parsed folder keys for candidate whose name contains the requested name
            for k, kv in params_from_path.items():
                if name in k:
                    return try_numeric(kv)
            return None

        valx = extract_param(param_x) if param_x else None
        valy = extract_param(param_y) if param_y else None

        metric_val = None
        if metric in rec:
            metric_val = try_numeric(rec[metric])
        else:
            # attempt to find metric field by suffix match (e.g. 'mean_position_error' might be present)
            mv = find_key_in_record(rec, metric)
            metric_val = try_numeric(mv) if mv is not None else None

        rows.append({
            "path": str(f),
            "param_x": valx,
            "param_y": valy,
            "metric": metric_val,
            **{k: v for k, v in rec.items()}
        })

    df = pd.DataFrame(rows)
    return df


# -----------------------
# Aggregation & plotting
# -----------------------
def summarize_grid(df: pd.DataFrame, agg: str = "min") -> Optional[pd.DataFrame]:
    if df.empty:
        return None
    valid = df.dropna(subset=["param_x", "param_y", "metric"])
    if valid.empty:
        return None
    if agg == "min":
        grouped = valid.groupby(["param_y", "param_x"])["metric"].min().reset_index()
    elif agg == "mean":
        grouped = valid.groupby(["param_y", "param_x"])["metric"].mean().reset_index()
    elif agg == "median":
        grouped = valid.groupby(["param_y", "param_x"])["metric"].median().reset_index()
    else:
        raise ValueError("agg must be one of 'min', 'mean', 'median'")
    pivot = grouped.pivot(index="param_y", columns="param_x", values="metric")
    return pivot


def plot_heatmap(pivot: pd.DataFrame, param_x: str, param_y: str, metric: str,
                 x_order: Optional[List[Any]] = None, y_order: Optional[List[Any]] = None,
                 out: Optional[Path] = None, log_color: bool = False,
                 sci: bool = False, sci_sig: int = 4, sci_limits: Tuple[int, int] = (-3, 3)):
    if pivot is None or pivot.empty:
        print("No grid data to plot.")
        return
    if x_order is not None:
        cols = [c for c in x_order if c in pivot.columns] + [c for c in pivot.columns if c not in (x_order or [])]
        pivot = pivot.reindex(columns=cols)
    if y_order is not None:
        idx = [i for i in (y_order or []) if i in pivot.index] + [i for i in pivot.index if i not in (y_order or [])]
        pivot = pivot.reindex(index=idx)

    fig, ax = plt.subplots(figsize=(10, 8))
    data = pivot.values.astype(float)
    x_vals = [str(c) for c in pivot.columns]
    y_vals = [str(r) for r in pivot.index]

    # determine normalization for log color scale if requested
    norm = None
    if log_color:
        finite_mask = np.isfinite(data)
        if not finite_mask.any():
            print("Warning: no finite data values found; falling back to linear color scale.")
            norm = None
        else:
            finite_vals = data[finite_mask]
            pos_mask = finite_vals > 0
            has_pos = np.any(pos_mask)
            has_neg = np.any(finite_vals < 0)
            has_zero = np.any(finite_vals == 0)

            if has_neg:
                # data contains negative and (maybe) positive -> use symmetric log normalization
                max_abs = max(abs(np.nanmin(finite_vals)), abs(np.nanmax(finite_vals)))
                linthresh = max_abs * 1e-3 if max_abs > 0 else 1e-3
                norm = SymLogNorm(linthresh=linthresh, vmin=np.nanmin(finite_vals), vmax=np.nanmax(finite_vals))
                print(f"Using SymLogNorm (linthresh={linthresh}) because data contains negative values.")
            elif has_pos:
                # no negatives, has positive values
                vmin_pos = finite_vals[finite_vals > 0].min()
                vmax = finite_vals.max()
                # if there are zeros, shift vmin to a small positive to avoid log(0)
                if has_zero:
                    vmin = vmin_pos * 1e-3 if vmin_pos > 0 else 1e-12
                    print("Data contains zeros; using a small vmin to avoid log(0).")
                else:
                    vmin = vmin_pos
                if vmin <= 0:
                    vmin = max(1e-12, abs(vmax) * 1e-12)
                norm = LogNorm(vmin=vmin, vmax=vmax)
                print(f"Using LogNorm (vmin={vmin}, vmax={vmax}).")
            else:
                # no positive values at all (all zeros or NaNs) -> cannot use log
                print("Warning: no positive values found; cannot apply logarithmic color scale. Falling back to linear.")
                norm = None

    # Prepare annotation formatting
    if sci:
        annot_fmt = ("{:.%de}" % sci_sig)
    else:
        # general format with 4 significant figures by default
        annot_fmt = "{:.4g}"

    # Apply scientific tick formatting if requested
    if sci:
        try:
            ax.ticklabel_format(style='sci', axis='both', scilimits=sci_limits, useMathText=True)
        except Exception:
            # older matplotlib implementations may not accept scilimits as list/tuple; ignore on failure
            try:
                ax.ticklabel_format(style='sci', axis='both', useMathText=True)
            except Exception:
                pass

    if _HAS_SEABORN:
        mask = np.isnan(data)
        # build annot matrix of formatted strings
        annot = np.full(data.shape, "", dtype=object)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                if np.isnan(val):
                    annot[i, j] = ""
                else:
                    try:
                        annot[i, j] = annot_fmt.format(val)
                    except Exception:
                        # fallback to default
                        annot[i, j] = "{:.4g}".format(val)
        kwargs = dict(mask=mask, ax=ax, cmap="viridis", cbar_kws={"label": metric},
                      xticklabels=x_vals, yticklabels=y_vals, annot=annot, fmt="")
        if norm is not None:
            kwargs["norm"] = norm
        sns.heatmap(data, **kwargs)
    else:
        if norm is not None:
            im = ax.imshow(data, aspect='auto', origin='lower', cmap="viridis", norm=norm)
        else:
            im = ax.imshow(data, aspect='auto', origin='lower', cmap="viridis")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(metric)
        ax.set_xticks(np.arange(len(x_vals)))
        ax.set_yticks(np.arange(len(y_vals)))
        ax.set_xticklabels(x_vals, rotation=45, ha="right")
        ax.set_yticklabels(y_vals)
        for i in range(len(y_vals)):
            for j in range(len(x_vals)):
                val = data[i, j]
                if not np.isnan(val):
                    try:
                        s = annot_fmt.format(val)
                    except Exception:
                        s = "{:.4g}".format(val)
                    ax.text(j, i, s, ha="center", va="center", color="w", fontsize=8)

    ax.set_xlabel(param_x or "param_x")
    ax.set_ylabel(param_y or "param_y")
    ax.set_title(f"{metric}: {param_y} vs {param_x}")
    fig.tight_layout()
    if out:
        fig.savefig(str(out), dpi=200)
        print(f"Saved heatmap to {out}")
    else:
        plt.show()
    plt.close(fig)


def find_best(df: pd.DataFrame) -> Optional[pd.Series]:
    if df.empty:
        return None
    valid = df.dropna(subset=["metric"])
    if valid.empty:
        return None
    idx = valid["metric"].idxmin()
    return valid.loc[idx]


# -----------------------
# CLI
# -----------------------
def main():
    p = argparse.ArgumentParser(description="Visualize 2D hyperparameter sweep and return best (lowest) metric.")
    p.add_argument("--base", required=True, help="Base sweep folder (e.g. outputs/multirun/DATE_TIME)")
    p.add_argument("--param_x", default=None, help="Hyperparameter name to use as X (e.g. lambda_g).")
    p.add_argument("--param_y", default=None, help="Hyperparameter name to use as Y (e.g. lambda_sigma).")
    p.add_argument("--metric", default="mean_position_error", help="Metric to visualize / minimize (default: mean_position_error)")
    p.add_argument("--file", choices=["jsonl", "csv"], default="jsonl", help="Which summary file type to prefer (jsonl preferred). Aggregated CSV is auto-detected.")
    p.add_argument("--agg", choices=["min", "mean", "median"], default="min", help="Agg function if multiple runs per cell")
    p.add_argument("--out", default=None, help="Output image file path for heatmap (PNG). If omitted, opens plot window.")
    p.add_argument("--log_color", action="store_true", help="Use a logarithmic color scale for the heatmap (handles positives/negatives).")
    p.add_argument("--agg_col", type=int, default=2, help="When reading stats-summary-aggregated.csv, pick this CSV column (1-based). Default=2 (second column, often the mean).")
    p.add_argument("--sci", action="store_true", help="Format axis tick labels and cell annotations using scientific notation.")
    p.add_argument("--sci_sig", type=int, default=4, help="Number of significant digits when formatting annotations in scientific notation (only used when --sci).")
    p.add_argument("--sci_limits", nargs=2, type=int, default=[-3, 3], help="Two ints (min max) for scilimits used by matplotlib ticklabel_format (default: -3 3).")
    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    # convert user-facing 1-based agg_col to 0-based internal index
    agg_col_idx = max(0, args.agg_col - 1)

    # Try to parse multirun.yaml first (for ordering / param lists)
    multirun_path = find_multirun_yaml(base)
    ordered_params: List[str] = []
    param_values_map: Dict[str, List[Any]] = {}
    if multirun_path:
        try:
            ordered_params, param_values_map = parse_multirun_yaml(multirun_path)
            print(f"Found multirun.yaml at {multirun_path}; detected ordered params: {ordered_params}")
        except Exception as e:
            print(f"Failed to parse multirun.yaml: {e}")

    # If user didn't set both params, try to detect top-2 varying params automatically
    param_x = args.param_x
    param_y = args.param_y
    if (param_x is None) or (param_y is None):
        detected = detect_top_varying_params(base, file_type=args.file, top_k=2)
        if detected and (param_x is None and param_y is None):
            if len(detected) >= 2:
                param_x, param_y = detected[0], detected[1]
                print(f"Auto-detected top varying params: {param_x}, {param_y}")
        elif detected:
            # only one param provided; choose complementary param
            if param_x is None:
                for cand in detected:
                    if cand != param_y:
                        param_x = cand
                        break
            if param_y is None:
                for cand in detected:
                    if cand != param_x:
                        param_y = cand
                        break

    if param_x is None or param_y is None:
        print("Warning: Could not determine two parameters to use as axes automatically.")
        print("Please provide --param_x and --param_y explicitly.")
        # but continue: build df with whatever was provided; it may still find param values in summaries
    else:
        print(f"Using param_x={param_x}, param_y={param_y}")

    df = build_dataframe(base, param_x or "", param_y or "", args.metric, file_type=args.file, agg_col_idx=agg_col_idx)
    if df.empty:
        print("No summary files found under base path.")
        return

    # ensure numeric conversion
    df["metric"] = pd.to_numeric(df["metric"], errors="coerce")
    df["param_x"] = df["param_x"].apply(try_numeric)
    df["param_y"] = df["param_y"].apply(try_numeric)

    orig_count = len(df)
    df_valid = df.dropna(subset=["param_x", "param_y", "metric"])
    dropped = orig_count - len(df_valid)
    if dropped > 0:
        print(f"Warning: {dropped} runs missing param_x/param_y/metric were ignored for grid aggregation; they remain in the full table.")

    pivot = summarize_grid(df, agg=args.agg)
    if pivot is None or pivot.empty:
        print("Couldn't build pivot grid - not enough valid data for param_x/param_y/metric.")
        print("Sample rows found (first 20):")
        with pd.option_context('display.max_columns', 200, 'display.width', 180):
            print(df.head(20))
        # Still print best run across all (by metric only)
        best = find_best(df)
        if best is not None:
            print("\nBest run across all found runs (ignoring missing params):")
            print(f"  metric ({args.metric}) = {best['metric']}")
            print(f"  summary file = {best['path']}")
        return

    # try to respect ordering from multirun.yaml when available
    x_order = None
    y_order = None
    if param_values_map and param_x in param_values_map:
        x_order = [try_numeric(v) for v in param_values_map[param_x]]
    if param_values_map and param_y in param_values_map:
        y_order = [try_numeric(v) for v in param_values_map[param_y]]

    out_path = Path(args.out) if args.out else None
    sci_limits_tuple = (args.sci_limits[0], args.sci_limits[1])
    plot_heatmap(pivot, param_x or "param_x", param_y or "param_y", args.metric,
                 x_order=x_order, y_order=y_order, out=out_path, log_color=args.log_color,
                 sci=args.sci, sci_sig=args.sci_sig, sci_limits=sci_limits_tuple)

    best = find_best(df)
    if best is None:
        print("No best run found (no numeric metric values).")
        return

    print("\nBest run (lowest metric) FOUND:")
    print(f"  metric ({args.metric}) = {best['metric']}")
    print(f"  summary file = {best['path']}")
    print(f"  parsed {param_x} = {best.get('param_x')}, parsed {param_y} = {best.get('param_y')}")
    extras = [k for k in best.index if k not in ("path", "param_x", "param_y", "metric")]
    if extras:
        print("\nOther summary fields (sample):")
        for k in extras[:20]:
            print(f"  {k}: {best[k]}")


if __name__ == "__main__":
    main()