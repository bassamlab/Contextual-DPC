#!/usr/bin/env python3
"""
Sweep2Dheatmap.py

Improved sweep visualizer with robust parameter detection and flexible multirun selection.

Notes:
- Use --list to print candidate multirun dirs, detected sweep params (from multirun.yaml),
  inferred param keys from run folder names, and available metric keys from a sample summary file.
  This is intended to help debug missing param_x/param_y/metric problems.
- The default metric (when --metric is not provided) is set to:
    drone0.[LOG-TRAC].tracking.err_x
  You can override it with --metric "<metric-key>".
  - Example run
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime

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


def _parse_timestamp_from_name(name: str) -> Optional[datetime]:
    """
    Try to parse common timestamp-like folder names such as:
      - 2025-10-31_10-05-35
      - 2025-10-31T10-05-35
      - 2025-10-31_10-05-35.123456
    Returns a datetime if parseable, else None.
    """
    if not name:
        return None
    # Normalize separators (allow both underscore and 'T' before time)
    patterns = [
        "%Y-%m-%d_%H-%M-%S.%f",
        "%Y-%m-%d_%H-%M-%S",
        "%Y-%m-%dT%H-%M-%S.%f",
        "%Y-%m-%dT%H-%M-%S",
    ]
    for fmt in patterns:
        try:
            return datetime.strptime(name, fmt)
        except Exception:
            continue
    return None


def _is_timestamp_dir(name: str) -> bool:
    return _parse_timestamp_from_name(name) is not None


def list_multirun_dirs(base: Path) -> List[Path]:
    """
    Return a list of candidate multirun directories.

    The function will:
      - If base itself contains multirun.yaml, return [base].
      - Otherwise, look at immediate children of base and return those that contain multirun.yaml.
      - If none found, do a shallow recursive search for multirun.yaml and return their parent dirs.

    Sorting behavior:
      - Prefer directories whose names parse as timestamps (YYYY-mm-dd_HH-MM-SS...), ordering them
        by parsed timestamp descending (newest first).
      - For non-timestamp names, fall back to filesystem mtime (descending).
      - This avoids accidental alphabetical selection when users rename folders.
    """
    if (base / "multirun.yaml").exists():
        return [base]

    candidates: List[Path] = []
    try:
        for p in base.iterdir():
            if p.is_dir() and (p / "multirun.yaml").exists():
                candidates.append(p)
    except Exception:
        pass

    if candidates:
        # Sort: timestamp dirs first (by parsed time desc), then remaining by mtime desc
        def sort_key(p: Path):
            ts = _parse_timestamp_from_name(p.name)
            if ts is not None:
                # timestamp dirs: sort before non-timestamp; use timestamp as primary key
                return (0, -ts.timestamp())
            try:
                m = p.stat().st_mtime
            except Exception:
                m = 0.0
            # non-timestamp dirs go after timestamp dirs
            return (1, -m)

        return sorted(candidates, key=sort_key)

    # fallback: recursive search but limit depth to avoid pathological scans
    found = []
    try:
        for f in base.rglob("multirun.yaml"):
            parent = f.parent
            if parent not in found:
                found.append(parent)
    except Exception:
        pass

    if not found:
        return []

    # sort with same timestamp/mtime preference
    def sort_key2(p: Path):
        ts = _parse_timestamp_from_name(p.name)
        if ts is not None:
            return (0, -ts.timestamp())
        try:
            m = p.stat().st_mtime
        except Exception:
            m = 0.0
        return (1, -m)

    found_sorted = sorted(found, key=sort_key2)
    return found_sorted


# -----------------------
# Run-name matching
# -----------------------
def matches_run_name(candidate_dir: Path, run_name: str) -> bool:
    """
    Decide if candidate_dir matches run_name. Matching rules:
      - exact match against directory name OR full path
      - substring match against directory name
      - substring match against hydra.sweep.subdir string in multirun.yaml
      - substring match against hydra.overrides.task entries (if present)
    """
    if not run_name:
        return False

    rn = run_name.lower()

    # exact name or path match first (allow specifying the folder name exactly)
    if rn == candidate_dir.name.lower() or rn == str(candidate_dir).lower():
        return True

    # substring match against directory name
    if rn in candidate_dir.name.lower():
        return True

    multirun_yaml = candidate_dir / "multirun.yaml"
    if not multirun_yaml.exists():
        return False

    try:
        doc = yaml.safe_load(multirun_yaml.open("r", encoding="utf-8"))
    except Exception:
        return False

    subdir = doc.get("hydra", {}).get("sweep", {}).get("subdir")
    if isinstance(subdir, str) and rn in subdir.lower():
        return True

    overrides = doc.get("hydra", {}).get("overrides", {}).get("task", []) or []
    for o in overrides:
        if isinstance(o, str) and rn in o.lower():
            return True

    # If subdir defines key=value pairs like name=..., also check values individually
    if isinstance(subdir, str):
        for m in re.finditer(r'([^_=\/\s]+)=\$\{([^}]+)\}', subdir):
            left, inside = m.group(1), m.group(2)
            if rn in left.lower() or rn in inside.lower():
                return True

    return False


def select_multirun_dir(base: Path, n_before: int = 0, run_name: Optional[str] = None) -> Optional[Path]:
    """
    Select a multirun directory given the base path and selection method.

    Behavior changes to avoid accidental alphabetical selection:
      - If base contains multirun.yaml -> return base.
      - Else find candidate multirun dirs under base.
      - If run_name provided: filter candidates by matches_run_name(run_name).
          * exact name or full path allowed.
      - If run_name is NOT provided: prefer timestamp-like directories (YYYY-mm-dd_HH-MM-SS).
          * If timestamp-like candidates exist, use those only.
          * If none exist, fall back to all candidates (with a warning).
      - Choose the candidate at index n_before from the sorted (newest-first) candidates.
    """
    candidates = list_multirun_dirs(base)
    if not candidates:
        return None

    # If user provided a run_name, filter by matching (exact or substring or YAML matches)
    if run_name:
        filtered = [c for c in candidates if matches_run_name(c, run_name)]
        if not filtered:
            # No filtered matches; return None to let caller know
            return None
        candidates = filtered
    else:
        # No run_name: prefer timestamp-like directories only
        ts_candidates = [c for c in candidates if _is_timestamp_dir(c.name)]
        if ts_candidates:
            candidates = ts_candidates
        else:
            # fallback: keep all candidates but warn (caller may print diagnostics)
            # We do not fail here; we just keep the existing ordering which already prefers mtime
            pass

    # candidates should already be sorted newest-first by list_multirun_dirs
    if n_before < 0:
        return None
    if n_before >= len(candidates):
        return None
    return candidates[n_before]


def find_summary_files(base: Path, file_type: str = "jsonl") -> List[Path]:
    """
    Find summary files. Supports:
      - stats-summary.jsonl
      - stats-summary.csv
      - stats-summary-aggregated.csv  (new format)
    Aggregated CSV is always considered; file_type controls the preferred other pattern.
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
# Note: robust parse that splits combined tokens like "name=exponential_sigma=0.01"
def parse_params_from_path(path: Path) -> Dict[str, str]:
    """
    Robustly parse key=value pairs from path parts.

    Handles cases where a single path part contains multiple key=value pairs joined by underscores,
    e.g. 'name=exponential_sigma=0.01' -> {'name': 'exponential', 'sigma': '0.01'}.

    It also supports plain key=value path parts (without underscores) and multiple path components.
    """
    params: Dict[str, str] = {}
    for part in reversed(path.parts):
        # split on underscores to separate tokens like "name=exponential" and "sigma=0.01"
        tokens = str(part).split("_")
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k:
                    params[k] = v
    return params


FOLDER_KV_RE = re.compile(r'([A-Za-z0-9_.\-]+)=([^_\/]+)')  # fallback regex (retained for other uses)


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
    Parse stats-summary-aggregated.csv.

    Behavior:
      - If the CSV contains a header row (first cell equals 'metric' case-insensitive),
        then try to select the column named by agg_field (case-insensitive). If not found,
        fall back to agg_col_idx.
      - If there is no header, treat the file as headerless and use agg_col_idx (0-based).
      - Returns mapping metric_name -> selected_value (or None).
    agg_col_idx is 0-based (internal), agg_field is a case-insensitive column name (e.g. "mean").
    """
    # Read the first line to detect header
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
        # Read with header and string dtype
        try:
            df = pd.read_csv(path, dtype=str).fillna('')
        except Exception as e:
            print(f"Failed to read aggregated CSV with header {path}: {e}")
            return None

        # Choose column: prefer agg_field if provided
        col_to_use = None
        if agg_field:
            # try case-insensitive exact match
            cols_lower = {c.lower(): c for c in df.columns}
            if agg_field.lower() in cols_lower:
                col_to_use = cols_lower[agg_field.lower()]
            else:
                # try more permissive normalization (remove brackets, non-alnum)
                def normalize(s: str) -> str:
                    return re.sub(r'[^a-z0-9]', '', s.lower())
                cols_norm = {normalize(c): c for c in df.columns}
                key_norm = normalize(agg_field)
                if key_norm in cols_norm:
                    col_to_use = cols_norm[key_norm]

        if col_to_use is None:
            # fallback to agg_col_idx if it exists (agg_col_idx is absolute CSV column index, 0-based)
            if 0 <= agg_col_idx < len(df.columns):
                col_to_use = df.columns[agg_col_idx]
            else:
                # if requested column index out-of-range, try the second column if present
                if len(df.columns) >= 2:
                    col_to_use = df.columns[1]
                else:
                    col_to_use = df.columns[0]

        # Build mapping: first column is metric name
        metric_col = df.columns[0]
        for _, row in df.iterrows():
            name = str(row[metric_col]).strip()
            if name == "":
                continue
            candidate = str(row[col_to_use]).strip()
            out[name] = try_numeric(candidate)
        print(f"Info: using aggregated CSV column '{col_to_use}' from file {path}")
        return out

    # No header: treat as headerless, read with header=None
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
                # scan for the first numeric / non-empty column after the name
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
# Multirun YAML parsing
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
# Auto-detect varying params
# -----------------------
def detect_top_varying_params(base: Path, file_type: str = "jsonl", top_k: int = 2) -> List[str]:
    files = find_summary_files(base, file_type=file_type)
    if not files:
        return []
    all_params: Dict[str, set] = {}
    for f in files:
        p = f.parent.parent
        parsed = parse_params_from_path(p)
        for k, v in parsed.items():
            all_params.setdefault(k, set()).add(v)
    counts = {k: len(vs) for k, vs in all_params.items()}
    if not counts:
        return []
    sorted_keys = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)
    return sorted_keys[:top_k]


# -----------------------
# Build DataFrame (robust)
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


def build_dataframe(base: Path, param_x: str, param_y: str, metric: str,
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

        valx = extract_param(param_x) if param_x else None
        valy = extract_param(param_y) if param_y else None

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

def area_averaged_heatmap(pivot: pd.DataFrame) -> pd.DataFrame:
    """
    For each cell, average with its four neighbors (up, down, left, right).
    Missing/NaN neighbors are not included in the mean.
    Returns new DataFrame, preserving row/column labels and NaN structure.
    """
    arr = pivot.values
    m, n = arr.shape
    avg = np.empty_like(arr, dtype=float)
    avg[:] = np.nan

    for i in range(m):
        for j in range(n):
            vals = []
            if np.isfinite(arr[i, j]):
                vals.append(arr[i, j])
            for ni, nj in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if 0 <= ni < m and 0 <= nj < n and np.isfinite(arr[ni, nj]):
                    vals.append(arr[ni, nj])
            if vals:
                avg[i, j] = np.mean(vals)
    return pd.DataFrame(avg, index=pivot.index, columns=pivot.columns)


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
                max_abs = max(abs(np.nanmin(finite_vals)), abs(np.nanmax(finite_vals)))
                linthresh = max_abs * 1e-3 if max_abs > 0 else 1e-3
                norm = SymLogNorm(linthresh=linthresh, vmin=np.nanmin(finite_vals), vmax=np.nanmax(finite_vals))
                print(f"Using SymLogNorm (linthresh={linthresh}) because data contains negative values.")
            elif has_pos:
                vmin_pos = finite_vals[finite_vals > 0].min()
                vmax = finite_vals.max()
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
                print("Warning: no positive values found; cannot apply logarithmic color scale. Falling back to linear.")
                norm = None

    # Prepare annotation formatting
    if sci:
        annot_fmt = ("{:.%de}" % sci_sig)
    else:
        annot_fmt = "{:.4g}"

    if sci:
        try:
            ax.ticklabel_format(style='sci', axis='both', scilimits=sci_limits, useMathText=True)
        except Exception:
            try:
                ax.ticklabel_format(style='sci', axis='both', useMathText=True)
            except Exception:
                pass

    if _HAS_SEABORN:
        mask = np.isnan(data)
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
    p.add_argument("--base", default="outputs/multirun", help="Base path containing multirun dirs (e.g. outputs/multirun) or a specific multirun folder (e.g. outputs/multirun/2025-10-30_13-56-06).")
    p.add_argument("--param_x", default=None, help="Hyperparameter name to use as X (e.g. lambda_g).")
    p.add_argument("--param_y", default=None, help="Hyperparameter name to use as Y (e.g. lambda_sigma).")
    p.add_argument("--metric", default="drone0.[LOG-TRAC].tracking.abs_tracking_error", help="Metric to visualize / minimize (default: drone0.[LOG-TRAC].tracking.err_x).")
    p.add_argument("--file", choices=["jsonl", "csv"], default="jsonl", help="Which summary file type to prefer (jsonl preferred). Aggregated CSV is auto-detected.")
    p.add_argument("--agg", choices=["min", "mean", "median"], default="min", help="Agg function if multiple runs per cell")
    p.add_argument("--out", default=None, help="Output image file path for heatmap (PNG). If omitted, opens plot window.")
    p.add_argument("--log_color", action="store_true", help="Use a logarithmic color scale for the heatmap (handles positives/negatives).")
    p.add_argument("--agg_col", type=int, default=2, help="When reading stats-summary-aggregated.csv, pick this CSV column (1-based). Default=2 (second column). Used as fallback if --agg_field not found.")
    p.add_argument("--agg_field", type=str, default="mean", help="When reading stats-summary-aggregated.csv, pick this column name (e.g. 'mean','min','max','spread'). Case-insensitive. Default='mean'.")
    p.add_argument("--sci", action="store_true", help="Format axis tick labels and cell annotations using scientific notation.")
    p.add_argument("--sci_sig", type=int, default=4, help="Number of significant digits when formatting annotations in scientific notation (only used when --sci).")
    p.add_argument("--sci_limits", nargs=2, type=int, default=[-3, 3], help="Two ints (min max) for scilimits used by matplotlib ticklabel_format (default: -3 3).")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Multiply all metric values by this factor before plotting and finding best run. Use 1 for no scaling, 1e6 for micro-units, etc.")
    p.add_argument("--list", action="store_true", help="List candidate multirun dirs, detected sweep parameters and available metric keys (for debugging parameter/metric detection).")
    p.add_argument("--area_avg", action="store_true",
                   help="Visualize map and report minimum for area (cell+neighbors) averaged metric.")

    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--n-before", type=int, default=0, help="Select the N-th run before the latest (0 = latest, 1 = previous, ...). Default=0.")
    sel.add_argument("--run-name", type=str, default=None, help="Select run by name substring. Matches directory name, hydra.sweep.subdir, or hydra.overrides.task entries in multirun.yaml. Exact folder name or full path may be provided to force selection.")

    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    # select multirun dir according to user's choice
    selected = select_multirun_dir(base, n_before=args.n_before, run_name=args.run_name)
    if selected is None:
        if args.run_name:
            print(f"No multirun directory under {base} matched run-name '{args.run_name}'.")
        else:
            print(f"No multirun directory found under {base} for n-before={args.n_before}.")
        return

    print(f"Using multirun directory: {selected}")
    multirun_path = selected / "multirun.yaml"
    ordered_params: List[str] = []
    param_values_map: Dict[str, List[Any]] = {}
    if multirun_path.exists():
        try:
            ordered_params, param_values_map = parse_multirun_yaml(multirun_path)
            print(f"Found multirun.yaml at {multirun_path}; detected ordered params from YAML: {ordered_params}")
        except Exception as e:
            print(f"Failed to parse multirun.yaml: {e}")
    else:
        # fallback: try to find any multirun.yaml up the tree
        multirun_found = find_multirun_yaml(selected)
        if multirun_found:
            try:
                ordered_params, param_values_map = parse_multirun_yaml(multirun_found)
                print(f"Found multirun.yaml at {multirun_found}; detected ordered params from YAML: {ordered_params}")
            except Exception as e:
                print(f"Failed to parse multirun.yaml: {e}")

    # If user only wants to inspect available params/metrics, print helpful diagnostics and exit.
    if args.list:
        print("\nCandidate multirun directories (newest-first):")
        cand_dirs = list_multirun_dirs(base)
        for i, d in enumerate(cand_dirs):
            tag = "(selected)" if d == selected else ""
            tsinfo = ""
            if _is_timestamp_dir(d.name):
                ts = _parse_timestamp_from_name(d.name)
                tsinfo = f" [timestamp:{ts.isoformat()}]" if ts else " [timestamp]"
            print(f"  [{i}] {d}{tsinfo} {tag}")

        print("\nParameters declared in multirun.yaml (ordered):")
        if ordered_params:
            for k in ordered_params:
                print(f"  - {k}: values = {param_values_map.get(k)}")
        else:
            print("  (none detected in multirun.yaml)")

        # Aggregate param keys found from run folder names under the selected multirun dir
        print("\nParameter keys discovered from run folder names (sample):")
        files = find_summary_files(selected, file_type=args.file)
        folder_keys = {}
        for f in files[:500]:
            parsed = parse_params_from_path(f.parent.parent)
            for k, v in parsed.items():
                folder_keys.setdefault(k, set()).add(v)
        if folder_keys:
            for k, vs in sorted(folder_keys.items()):
                sample_vals = list(sorted(vs))[:10]
                print(f"  - {k}: {len(vs)} unique values, sample -> {sample_vals}")
        else:
            print("  (no key=value pairs found in run folder names)")

        # Show metric keys from the first non-empty summary file
        print("\nAvailable metric/summary keys from a sample summary file:")
        sample_rec = None
        files = find_summary_files(selected, file_type=args.file)
        for f in files:
            fname = f.name.lower()
            if "stats-summary-aggregated.csv" in fname:
                rec = read_aggregated_csv(f, agg_col_idx=max(0, args.agg_col - 1), agg_field=args.agg_field)
                if rec:
                    sample_rec = rec
                    break
            elif fname.endswith(".jsonl"):
                rec = read_last_jsonl(f)
                if rec:
                    sample_rec = rec
                    break
            else:
                rec = read_last_csv(f)
                if rec:
                    sample_rec = rec
                    break
        if sample_rec:
            keys = list(sample_rec.keys())
            print(f"  Found {len(keys)} keys. Showing first 50:")
            for k in keys[:50]:
                print(f"    - {k}")
        else:
            print("  No usable summary records found under selected multirun dir.")

        print("\nHints:")
        print(" - If your param values appear in run folder names like 'name=gaussian_sigma=0.1', you can reference")
        print("   them as --param_x name and --param_y sigma (or use full dotted names if present in summary records).")
        print(" - If your metric is not the default, use --metric with one of the keys listed above.")
        return

    param_x = args.param_x
    param_y = args.param_y
    if (param_x is None) or (param_y is None):
        detected = detect_top_varying_params(selected, file_type=args.file, top_k=2)
        if detected and (param_x is None and param_y is None):
            if len(detected) >= 2:
                param_x, param_y = detected[0], detected[1]
                print(f"Auto-detected top varying params: {param_x}, {param_y}")
        elif detected:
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
    else:
        print(f"Using param_x={param_x}, param_y={param_y}")

    # convert user-facing 1-based agg_col to 0-based internal index
    agg_col_idx = max(0, args.agg_col - 1)
    agg_field = args.agg_field

    df = build_dataframe(selected, param_x or "", param_y or "", args.metric, file_type=args.file, agg_col_idx=agg_col_idx, agg_field=agg_field)
    if df.empty:
        print("No summary files found under selected multirun path.")
        return

    df["metric"] = pd.to_numeric(df["metric"], errors="coerce")
    df["param_x"] = df["param_x"].apply(try_numeric)
    df["param_y"] = df["param_y"].apply(try_numeric)

    orig_count = len(df)
    df_valid = df.dropna(subset=["param_x", "param_y", "metric"])
    dropped = orig_count - len(df_valid)
    if dropped > 0:
        print(f"Warning: {dropped} runs missing param_x/param_y/metric were ignored for grid aggregation; they remain in the full table.")

    # ==== SCALE METRIC VALUES ====
    metric_scale = args.scale
    metric_scale_suffix = ""
    if metric_scale != 1.0:
        power = int(np.log10(metric_scale)) if metric_scale != 0 else 0
        # Check exact power of ten for nice label
        if np.isclose(metric_scale, 10 ** power):
            metric_scale_suffix = f" (×10^{power})"
        else:
            metric_scale_suffix = f" (×{metric_scale:g})"
        df["metric"] *= metric_scale

    pivot = summarize_grid(df, agg=args.agg)
    if pivot is None or pivot.empty:
        print("Couldn't build pivot grid - not enough valid data for param_x/param_y/metric.")
        print("Sample rows found (first 20):")
        with pd.option_context('display.max_columns', 300, 'display.width', 240):
            print(df.head(20))
        best = find_best(df)
        if best is not None:
            print("\nBest run across all found runs (ignoring missing params):")
            print(f"  metric ({args.metric}) = {best['metric']}")
            print(f"  summary file = {best['path']}")
        return

    if getattr(args, "area_avg", False):
        pivot = area_averaged_heatmap(pivot)
        print("Note: Using area-averaged heatmap for visualization and minima search.")

    x_order = None
    y_order = None
    if param_values_map and param_x in param_values_map:
        x_order = [try_numeric(v) for v in param_values_map[param_x]]
    if param_values_map and param_y in param_values_map:
        y_order = [try_numeric(v) for v in param_values_map[param_y]]

    out_path = Path(args.out) if args.out else None
    sci_limits_tuple = (args.sci_limits[0], args.sci_limits[1])

    metric_for_label = args.metric + metric_scale_suffix
    plot_heatmap(pivot, param_x or "param_x", param_y or "param_y", metric_for_label,
                 x_order=x_order, y_order=y_order, out=out_path, log_color=args.log_color,
                 sci=args.sci, sci_sig=args.sci_sig, sci_limits=sci_limits_tuple)

    best = find_best(df)
    if best is None:
        print("No best run found (no numeric metric values).")
        return

    print("\nBest run (lowest metric) FOUND:")
    print(f"  metric ({args.metric}) = {best['metric']}" + (f"  [AFTER ×{metric_scale:g} scaling]" if metric_scale != 1 else ""))
    print(f"  summary file = {best['path']}")
    print(f"  parsed {param_x} = {best.get('param_x')}, parsed {param_y} = {best.get('param_y')}")
    extras = [k for k in best.index if k not in ("path", "param_x", "param_y", "metric")]
    if extras:
        print("\nOther summary fields (sample):")
        for k in extras[:20]:
            print(f"  {k}: {best[k]}")


if __name__ == "__main__":
    main()