#!/usr/bin/env python3
"""
sweep1d_visualize.py

1D hyperparameter sweep visualizer modeled on sweep_visualize.py.

Features:
- Auto-detects summary files (jsonl / csv / stats-summary-aggregated.csv).
- Robust matching from metric name -> record key (handles bracketed tags).
- Tries to infer the varying parameter from multirun.yaml or by scanning folders.
- Aggregation options: min / mean / median.
- Optionally plots error bars (std) when multiple runs per parameter value exist.
- Scientific formatting options for axis ticks and annotations (--sci).

Usage example:
  python sweep1d_visualize.py --base outputs/multirun/DATE_TIME --param lr --metric mean_position_error
"""
from __future__ import annotations
import argparse
import json
import os
import re
import csv
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from matplotlib.ticker import ScalarFormatter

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
    Same discovery semantics as sweep_visualize.py:
      - stats-summary.jsonl
      - stats-summary.csv
      - stats-summary-aggregated.csv  (always considered)
    """
    patterns = []
    if file_type == "jsonl":
        patterns.append("*/stats/stats-summary.jsonl")
    elif file_type == "csv":
        patterns.append("*/stats/stats-summary.csv")
    patterns.append("*/stats/stats-summary-aggregated.csv")

    # include fallbacks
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
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        row = df.iloc[-1].to_dict()
        return {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
    except Exception:
        return None


def read_aggregated_csv(path: Path, agg_col_idx: int = 1, agg_field: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Same logic as in sweep_visualize.py: return mapping metric_name -> selected_value
    """
    try:
        with path.open("r", encoding="utf-8") as f:
            first_line = f.readline()
    except Exception as e:
        print(f"Failed to open aggregated CSV {path}: {e}")
        return None

    has_header = False
    first_token = ""
    if first_line:
        first_token = first_line.strip().split(",")[0].strip().lower()
        if first_token == "metric" or first_token == "name":
            has_header = True

    out: Dict[str, Any] = {}

    if has_header:
        try:
            df = pd.read_csv(path, dtype=str).fillna('')
        except Exception as e:
            print(f"Failed to read aggregated CSV with header {path}: {e}")
            return None

        col_to_use = None
        if agg_field:
            cols_lower = {c.lower(): c for c in df.columns}
            if agg_field.lower() in cols_lower:
                col_to_use = cols_lower[agg_field.lower()]
            else:
                def normalize(s: str) -> str:
                    return re.sub(r'[^a-z0-9]', '', s.lower())
                cols_norm = {normalize(c): c for c in df.columns}
                key_norm = normalize(agg_field)
                if key_norm in cols_norm:
                    col_to_use = cols_norm[key_norm]

        if col_to_use is None:
            if 0 <= agg_col_idx < len(df.columns):
                col_to_use = df.columns[agg_col_idx]
            else:
                if len(df.columns) >= 2:
                    col_to_use = df.columns[1]
                else:
                    col_to_use = df.columns[0]

        metric_col = df.columns[0]
        for _, row in df.iterrows():
            name = str(row[metric_col]).strip()
            if name == "":
                continue
            candidate = str(row[col_to_use]).strip()
            out[name] = try_numeric(candidate)
        print(f"Info: using aggregated CSV column '{col_to_use}' from file {path}")
        return out

    try:
        df = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    except Exception as e:
        print(f"Failed to read aggregated CSV (no header) {path}: {e}")
        return None

    for idx, row in df.iterrows():
        if len(row) == 0:
            continue
        name = str(row.iloc[0]).strip()
        if name == "":
            continue
        value = None
        try:
            if 0 <= agg_col_idx < len(row):
                candidate = str(row.iloc[agg_col_idx]).strip()
                value = try_numeric(candidate)
            else:
                for j in range(1, len(row)):
                    cand = str(row.iloc[j]).strip()
                    if cand.lower() not in ("", "none", "nan"):
                        value = try_numeric(cand)
                        break
        except Exception:
            value = None
        out[name] = value
    print(f"Info: using aggregated CSV column index {agg_col_idx} from file {path}")
    return out


# -----------------------
# Multirun YAML parsing (to try preserve ordering)
# -----------------------
def parse_multirun_yaml(path: Path) -> Tuple[List[str], Dict[str, List[Any]]]:
    with path.open("r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    ordered: List[str] = []
    values: Dict[str, List[Any]] = {}

    subdir = None
    try:
        subdir = doc.get("hydra", {}).get("sweep", {}).get("subdir")
    except Exception:
        subdir = None

    if isinstance(subdir, str):
        pairs = re.findall(r'([^_=\/\s]+)=\$\{([^}]+)\}', subdir)
        for left, inside in pairs:
            inside_key = inside.split(".")[-1]
            ordered.append(left if left else inside_key)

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
# Key matching helpers (same robust behavior)
# -----------------------
def find_key_in_record(rec: Dict[str, Any], key: str) -> Optional[Any]:
    if key in rec:
        return rec[key]
    for k in rec:
        if isinstance(k, str) and k.split(".")[-1] == key:
            return rec[k]
    for k in rec:
        if isinstance(k, str) and k.lower() == key.lower():
            return rec[k]
    return None


def find_key_match(rec: Dict[str, Any], key: str) -> Tuple[Optional[Any], Optional[str]]:
    if not key:
        return None, None

    def iter_keys():
        for k in rec:
            if isinstance(k, str):
                yield k

    key_strip = key.strip()
    key_lower = key_strip.lower()

    if key in rec:
        return rec[key], key

    for k in iter_keys():
        if k.split(".")[-1] == key_strip:
            return rec[k], k

    for k in iter_keys():
        if k.lower() == key_lower:
            return rec[k], k

    def remove_bracketed(s: str) -> str:
        return re.sub(r'\[.*?\]', '', s)

    def remove_square_brackets(s: str) -> str:
        return s.replace("[", "").replace("]", "")

    def alnum_only(s: str) -> str:
        return re.sub(r'[^a-z0-9]', '', s.lower())

    key_no_bracketed = remove_bracketed(key_lower)
    key_no_sq = remove_square_brackets(key_lower)
    key_alnum = alnum_only(key_lower)

    for k in iter_keys():
        kl = k.lower()
        if remove_bracketed(kl) == key_no_bracketed:
            return rec[k], k
        if remove_square_brackets(kl) == key_no_sq:
            return rec[k], k
        if alnum_only(kl) == key_alnum and key_alnum != "":
            return rec[k], k

    for k in iter_keys():
        if key_lower in k.lower():
            return rec[k], k
    for k in iter_keys():
        if k.lower() in key_lower:
            return rec[k], k

    return None, None


# -----------------------
# Build DataFrame for 1D sweep (robust)
# -----------------------
def build_dataframe_1d(base: Path, param: str, metric: str,
                       file_type: str = "jsonl", agg_col_idx: int = 1, agg_field: Optional[str] = "mean") -> pd.DataFrame:
    files = find_summary_files(base, file_type=file_type)
    rows = []
    for f in files:
        rec: Optional[Dict[str, Any]] = None
        fname = f.name.lower()
        if "stats-summary-aggregated.csv" in fname:
            agg_map = read_aggregated_csv(f, agg_col_idx=agg_col_idx, agg_field=agg_field)
            if agg_map is None:
                continue
            rec = agg_map
        elif fname.endswith(".jsonl"):
            rec = read_last_jsonl(f)
        else:
            rec = read_last_csv(f)

        if not rec:
            continue
        run_folder = f.parent.parent
        params_from_path = parse_params_from_path(run_folder)

        def extract_param(name: str):
            if not name:
                return None
            if name in params_from_path:
                return try_numeric(params_from_path[name])
            v = find_key_in_record(rec, name)
            if v is not None:
                return try_numeric(v)
            for k, kv in params_from_path.items():
                if k.endswith(name):
                    return try_numeric(kv)
            for k, kv in params_from_path.items():
                if name in k:
                    return try_numeric(kv)
            return None

        val = extract_param(param) if param else None

        metric_val = None
        matched_key = None
        mv, mk = find_key_match(rec, metric)
        if mv is not None:
            metric_val = try_numeric(mv)
            matched_key = mk
            if mk is not None and mk != metric:
                print(f"Info: metric '{metric}' matched record key '{mk}' in file {f}")
        else:
            metric_val = None

        rows.append({
            "path": str(f),
            "param": val,
            "metric": metric_val,
            **{k: v for k, v in rec.items()}
        })

    df = pd.DataFrame(rows)
    return df


# -----------------------
# Aggregation & plotting for 1D
# -----------------------
def summarize_1d(df: pd.DataFrame, agg: str = "min") -> Optional[pd.DataFrame]:
    """
    Returns a DataFrame indexed by param value with columns:
      - metric (aggregated as requested)
      - metric_std (std of metric across runs for same param)
      - count (number of runs)
    """
    if df.empty:
        return None
    valid = df.dropna(subset=["param", "metric"])
    if valid.empty:
        return None

    grouped = valid.groupby("param")["metric"]
    if agg == "min":
        agg_series = grouped.min()
    elif agg == "mean":
        agg_series = grouped.mean()
    elif agg == "median":
        agg_series = grouped.median()
    else:
        raise ValueError("agg must be one of 'min', 'mean', 'median'")

    std_series = grouped.std().fillna(0.0)
    count_series = grouped.count()

    out = pd.DataFrame({
        "metric": agg_series,
        "metric_std": std_series,
        "count": count_series
    })
    # make sure index is sorted in natural numeric order if possible
    try:
        numeric_index = [try_numeric(i) for i in out.index]
        if all(isinstance(x, (int, float)) for x in numeric_index):
            out.index = numeric_index
            out = out.sort_index()
    except Exception:
        pass

    return out


def plot_1d(summary: pd.DataFrame, param_name: str, metric_name: str,
            x_order: Optional[List[Any]] = None, out: Optional[Path] = None,
            show_errorbars: bool = True, log_y: bool = False,
            sci: bool = False, sci_sig: int = 4, sci_limits: Tuple[int, int] = (-3, 3)):
    if summary is None or summary.empty:
        print("No 1D summary data to plot.")
        return

    df = summary.copy()
    # If x_order (from multirun.yaml) provided, try to use it; otherwise use index
    if x_order is not None:
        # convert order items to numeric when possible
        ordered = [try_numeric(x) for x in x_order]
        # keep only those present in df
        present = [x for x in ordered if x in df.index]
        # then append any remaining
        remaining = [x for x in df.index if x not in present]
        new_index = present + remaining
        df = df.reindex(new_index)

    x_vals = list(df.index)
    y_vals = df["metric"].astype(float).values
    errs = df["metric_std"].astype(float).values if "metric_std" in df.columns else np.zeros_like(y_vals)

    fig, ax = plt.subplots(figsize=(10, 6))
    if _HAS_SEABORN:
        sns.lineplot(x=x_vals, y=y_vals, marker="o", ax=ax)
        if show_errorbars and errs is not None:
            ax.errorbar(x_vals, y_vals, yerr=errs, fmt="none", ecolor="gray", capsize=3)
    else:
        ax.plot(x_vals, y_vals, marker="o", linestyle="-")
        if show_errorbars and errs is not None:
            ax.errorbar(x_vals, y_vals, yerr=errs, fmt="none", ecolor="gray", capsize=3)

    if log_y:
        try:
            ax.set_yscale("log")
        except Exception:
            print("Warning: failed to set logarithmic y scale.")

    ax.set_xlabel(param_name or "param")
    ax.set_ylabel(metric_name or "metric")
    ax.set_title(f"{metric_name}: {param_name} (1D sweep)")
    ax.grid(True, linestyle="--", alpha=0.4)

    # scientific formatting if requested
    if sci:
        try:
            ax.ticklabel_format(style='sci', axis='y', scilimits=sci_limits, useMathText=True)
        except Exception:
            try:
                ax.ticklabel_format(style='sci', axis='y', useMathText=True)
            except Exception:
                pass

    # annotate points with values (scientific formatting if requested)
    for xi, yi in zip(x_vals, y_vals):
        try:
            if sci:
                s = ("{:.%de}" % sci_sig).format(yi)
            else:
                s = "{:.4g}".format(yi)
        except Exception:
            s = str(yi)
        ax.annotate(s, (xi, yi), textcoords="offset points", xytext=(0, 6), ha='center', fontsize=8)

    fig.tight_layout()
    if out:
        fig.savefig(str(out), dpi=200)
        print(f"Saved 1D plot to {out}")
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


def detect_top_varying_param(base: Path, file_type: str = "jsonl") -> Optional[str]:
    files = find_summary_files(base, file_type=file_type)
    if not files:
        return None
    all_params: Dict[str, set] = {}
    for f in files:
        p = f.parent.parent
        parsed = parse_params_from_path(p)
        for k, v in parsed.items():
            all_params.setdefault(k, set()).add(v)
    if not all_params:
        return None
    counts = {k: len(vs) for k, vs in all_params.items()}
    if not counts:
        return None
    # choose key with highest variety
    sorted_keys = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)
    return sorted_keys[0]


# -----------------------
# CLI
# -----------------------
def main():
    p = argparse.ArgumentParser(description="Visualize 1D hyperparameter sweep and return best (lowest) metric.")
    p.add_argument("--base", required=True, help="Base sweep folder (e.g. outputs/multirun/DATE_TIME)")
    p.add_argument("--param", default=None, help="Hyperparameter name to analyze (e.g. lr).")
    p.add_argument("--metric", default="mean_position_error", help="Metric to analyze / minimize (default: mean_position_error)")
    p.add_argument("--file", choices=["jsonl", "csv"], default="jsonl", help="Which summary file type to prefer (jsonl preferred). Aggregated CSV is auto-detected.")
    p.add_argument("--agg", choices=["min", "mean", "median"], default="min", help="Agg function if multiple runs per param value")
    p.add_argument("--out", default=None, help="Output image file path (PNG). If omitted, opens a plot window.")
    p.add_argument("--log_y", action="store_true", help="Use logarithmic y-axis for the plot.")
    p.add_argument("--show_err", action="store_true", help="Show error bars (std) when multiple runs per param value exist.")
    p.add_argument("--agg_col", type=int, default=2, help="When reading stats-summary-aggregated.csv, pick this CSV column (1-based). Default=2 (second column). Used as fallback if --agg_field not found.")
    p.add_argument("--agg_field", type=str, default="mean", help="When reading stats-summary-aggregated.csv, pick this column name (e.g. 'mean'). Case-insensitive. Default='mean'.")
    p.add_argument("--sci", action="store_true", help="Format axis tick labels and annotations using scientific notation.")
    p.add_argument("--sci_sig", type=int, default=4, help="Number of significant digits when formatting annotations in scientific notation (only used when --sci).")
    p.add_argument("--sci_limits", nargs=2, type=int, default=[-3, 3], help="Two ints (min max) for scilimits used by matplotlib ticklabel_format (default: -3 3).")
    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    agg_col_idx = max(0, args.agg_col - 1)
    agg_field = args.agg_field

    multirun_path = find_multirun_yaml(base)
    ordered_params: List[str] = []
    param_values_map: Dict[str, List[Any]] = {}
    if multirun_path:
        try:
            ordered_params, param_values_map = parse_multirun_yaml(multirun_path)
            print(f"Found multirun.yaml at {multirun_path}; detected ordered params: {ordered_params}")
        except Exception as e:
            print(f"Failed to parse multirun.yaml: {e}")

    param = args.param
    if param is None:
        detected = detect_top_varying_param(base, file_type=args.file)
        if detected:
            param = detected
            print(f"Auto-detected varying parameter: {param}")
        else:
            print("Warning: Could not auto-detect a varying parameter. Please provide --param explicitly.")
            # continue; build_dataframe_1d will still parse runs but many will be missing param

    df = build_dataframe_1d(base, param or "", args.metric, file_type=args.file, agg_col_idx=agg_col_idx, agg_field=agg_field)
    if df.empty:
        print("No summary files found under base path.")
        return

    df["metric"] = pd.to_numeric(df["metric"], errors="coerce")
    df["param"] = df["param"].apply(try_numeric)

    orig_count = len(df)
    df_valid = df.dropna(subset=["param", "metric"])
    dropped = orig_count - len(df_valid)
    if dropped > 0:
        print(f"Warning: {dropped} runs missing param/metric were ignored for aggregation; they remain in the full table.")

    summary = summarize_1d(df, agg=args.agg)
    if summary is None or summary.empty:
        print("Couldn't build 1D summary - not enough valid data for param/metric.")
        print("Sample rows found (first 20):")
        with pd.option_context('display.max_columns', 300, 'display.width', 240):
            print(df.head(20))
        best = find_best(df)
        if best is not None:
            print("\nBest run across all found runs (ignoring missing params):")
            print(f"  metric ({args.metric}) = {best['metric']}")
            print(f"  summary file = {best['path']}")
        return

    x_order = None
    if param_values_map and param in param_values_map:
        x_order = [try_numeric(v) for v in param_values_map[param]]

    out_path = Path(args.out) if args.out else None
    sci_limits_tuple = (args.sci_limits[0], args.sci_limits[1])
    plot_1d(summary, param or "param", args.metric,
            x_order=x_order, out=out_path, show_errorbars=args.show_err,
            log_y=args.log_y, sci=args.sci, sci_sig=args.sci_sig, sci_limits=sci_limits_tuple)

    best = find_best(df)
    if best is None:
        print("No best run found (no numeric metric values).")
        return

    print("\nBest run (lowest metric) FOUND:")
    print(f"  metric ({args.metric}) = {best['metric']}")
    print(f"  summary file = {best['path']}")
    print(f"  parsed {param} = {best.get('param')}")
    extras = [k for k in best.index if k not in ("path", "param", "metric")]
    if extras:
        print("\nOther summary fields (sample):")
        for k in extras[:20]:
            print(f"  {k}: {best[k]}")


if __name__ == "__main__":
    main()