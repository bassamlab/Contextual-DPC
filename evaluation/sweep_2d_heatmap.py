"""
Note: New helpers intended to be imported by external batch scripts that orchestrate
saving heatmaps for many multirun runs.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import math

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

def list_multirun_dirs(base: Path) -> List[Path]:
    """
    Find multirun dirs under `base` and return them sorted alphabetically (case-insensitive).
    If base itself contains multirun.yaml, return [base].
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

    if not candidates:
        found = []
        try:
            for f in base.rglob("multirun.yaml"):
                parent = f.parent
                if parent not in found:
                    found.append(parent)
        except Exception:
            pass
        candidates = found

    # Sort alphabetically by directory name (case-insensitive)
    try:
        candidates = sorted(candidates, key=lambda p: p.name.lower())
    except Exception:
        pass

    return list(reversed(candidates))


def find_summary_files(base: Path, file_type: str = "jsonl") -> List[Path]:
    patterns = []
    if file_type == "jsonl":
        patterns.append("*/stats/stats-summary.jsonl")
    elif file_type == "csv":
        patterns.append("*/stats/stats-summary.csv")
    patterns.append("*/stats/stats-summary-aggregated.csv")
    if file_type != "jsonl":
        patterns.append("*/stats/stats-summary.jsonl")
    if file_type != "csv":
        patterns.append("*/stats/stats-summary.csv")

    found = []
    for pat in patterns:
        found.extend(list(base.rglob(pat)))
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
def parse_params_from_path(path: Path) -> Dict[str, str]:
    # legacy fallback: still available, but primary source now is run config YAML
    params: Dict[str, str] = {}
    for part in reversed(path.parts):
        tokens = str(part).split("_")
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k:
                    params[k] = v
    return params


FOLDER_KV_RE = re.compile(r'([A-Za-z0-9_.\-]+)=([^_\/]+)')


def try_numeric(s: Any):
    if s is None:
        return None
    if isinstance(s, (int, float, np.floating, np.integer)):
        return float(s)
    try:
        s_str = str(s)
        if s_str.lower() in ("nan", "none", ""):
            return None
        if re.search(r'[\.eE]', s_str):
            return float(s_str)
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
    return out


# -----------------------
# Multirun YAML parsing
# -----------------------
def parse_multirun_yaml(path: Path) -> Tuple[ List[str], List[Any] ]:
    """"
    Retruns ordered list of param names and list of values for each param.
    - Swept parameters
    - Swept values
    - Override values except +hydra
    """
    with path.open("r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    sweep = doc['hydra']['sweeper']['params']
    xy_name = list(sweep.keys())
    xy_vals = {sweep[xy_name[0]],sweep[xy_name[1]]}

    overrides = doc['hydra']['overrides']['task']
    return xy_name, xy_vals, overrides


# -----------------------
# New: run config helpers (use YAML config inside each run dir)
# -----------------------
def _try_read_run_config(run_dir: Path) -> Dict[str, Any]:
    """
    Try to locate and read the run configuration YAML produced by hydra within a run directory.
    Common locations tried (in order):
      - run_dir / ".hydra" / "config.yaml"
      - run_dir / "config.yaml"
      - run_dir / ".hydra" / "hydra_config.yaml"
    Returns parsed YAML dict or {} on failure.
    """
    candidates = [
        run_dir / ".hydra" / "config.yaml",
        run_dir / "config.yaml",
        run_dir / ".hydra" / "hydra_config.yaml",
        run_dir / ".hydra" / "config.yml",
        run_dir / "config.yml",
    ]
    for p in candidates:
        try:
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    doc = yaml.safe_load(f) or {}
                    if isinstance(doc, dict):
                        return doc
        except Exception:
            continue
    return {}


def _flatten_config(d: Dict[str, Any], parent: str = "") -> Dict[str, Any]:
    """
    Flatten nested dict into dot-separated keys, e.g. {'controller': {'lambda_g': 0.1}}
    -> {'controller.lambda_g': 0.1}
    """
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{parent}.{k}" if parent else k
        if isinstance(v, dict):
            out.update(_flatten_config(v, key))
        else:
            out[key] = v
    return out

# -----------------------
# Build DataFrame (robust) - now uses run config YAML values when available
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
    """
    Build dataframe of runs. For each run, prefer reading the Hydra run config YAML
    (flattened) to obtain parameter values (e.g. controller.lambda_g). Legacy
    parsing from folder names is kept as a fallback.
    """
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

        # Read run config from YAML (preferred)
        run_config = _try_read_run_config(run_folder)
        run_config_flat = _flatten_config(run_config) if isinstance(run_config, dict) else {}

        # also keep parsed folder kvs as fallback
        params_from_path = parse_params_from_path(run_folder)

        def extract_param_raw_and_num(name: str):
            if not name:
                return None, None
            # First preference: exact dotted name in run_config_flat (e.g. "controller.lambda_g")
            if name in run_config_flat:
                raw = run_config_flat[name]
                return (str(raw), try_numeric(raw))
            # Try last segment match, e.g. user provided "lambda_g" matches "controller.lambda_g"
            last = name.split(".")[-1]
            for k, v in run_config_flat.items():
                if k.split(".")[-1] == last:
                    return (str(v), try_numeric(v))
            # try direct keys in record summary
            v = find_key_in_record(rec, name)
            if v is not None:
                return str(v), try_numeric(v)
            # fallback to folder kv parsing
            if name in params_from_path:
                raw = params_from_path[name]
                return raw, try_numeric(raw)
            for k, kv in params_from_path.items():
                if k.endswith(name):
                    return kv, try_numeric(kv)
            for k, kv in params_from_path.items():
                if name in k:
                    return kv, try_numeric(kv)
            # nothing found
            return None, None

        raw_x, valx = extract_param_raw_and_num(param_x) if param_x else (None, None)
        raw_y, valy = extract_param_raw_and_num(param_y) if param_y else (None, None)

        metric_val = None
        mv, mk = find_key_match(rec, metric)
        if mv is not None:
            metric_val = try_numeric(mv)
            if mk is not None and mk != metric:
                print(f"Info: metric '{metric}' matched record key '{mk}' in file {f}")

        # include flattened run config keys into the row as convenience (prefix rc:)
        rc_prefixed = {f"rc:{k}": v for k, v in run_config_flat.items()}

        rows.append({
            "path": str(f),
            "param_x": valx,
            "param_y": valy,
            "param_x_raw": None if raw_x is None else str(raw_x),
            "param_y_raw": None if raw_y is None else str(raw_y),
            "metric": metric_val,
            **(rec if isinstance(rec, dict) else {}),
            **rc_prefixed
        })

    df = pd.DataFrame(rows)
    return df


# -----------------------
# Alignment & numeric helpers
# -----------------------
def _align_order_with_labels(order: Optional[List[Any]], labels) -> List[Any]:
    if order is None:
        return list(labels)
    labels_list = list(labels)
    matched = set()
    out = []

    def _num_val(x):
        if x is None:
            return None
        s = str(x)
        m = re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None

    # First pass: strict match (identity or str equality)
    for o in order:
        found = False
        o_str = str(o)
        for lab in labels_list:
            if lab in matched:
                continue
            if lab == o or str(lab) == o_str:
                out.append(lab)
                matched.add(lab)
                found = True
                break
        if found:
            continue

    # Second pass: numeric match (if both contain a numeric token)
    for o in order:
        o_str = str(o)
        if any((lab == o or str(lab) == o_str) for lab in out):
            continue
        o_num = _num_val(o)
        if o_num is None:
            continue
        for lab in labels_list:
            if lab in matched:
                continue
            lab_num = _num_val(lab)
            if lab_num is not None and np.isclose(o_num, lab_num):
                out.append(lab)
                matched.add(lab)
                break

    for lab in labels_list:
        if lab not in matched and lab not in out:
            out.append(lab)
    return out


def _numeric_value(label: Optional[Any]) -> Optional[float]:
    if label is None:
        return None
    s = str(label)
    m = re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


# -----------------------
# Aggregation & plotting
# -----------------------
def summarize_grid(df: pd.DataFrame, agg: str = "min") -> Optional[pd.DataFrame]:
    if df.empty:
        return None

    if "param_x_raw" not in df.columns or "param_y_raw" not in df.columns:
        tmp = df.copy()
        tmp["param_x_raw"] = tmp.get("param_x").apply(lambda v: None if v is None else str(v))
        tmp["param_y_raw"] = tmp.get("param_y").apply(lambda v: None if v is None else str(v))
        df = tmp
    else:
        df = df.copy()

    valid = df.dropna(subset=["param_x_raw", "param_y_raw", "metric"])
    if valid.empty:
        return None

    x_order = list(dict.fromkeys(valid["param_x_raw"].tolist()))
    y_order = list(dict.fromkeys(valid["param_y_raw"].tolist()))

    valid["param_x_raw"] = pd.Categorical(valid["param_x_raw"], categories=x_order, ordered=True)
    valid["param_y_raw"] = pd.Categorical(valid["param_y_raw"], categories=y_order, ordered=True)

    if agg == "min":
        grouped = valid.groupby(["param_y_raw", "param_x_raw"], sort=False)["metric"].min().reset_index()
    elif agg == "mean":
        grouped = valid.groupby(["param_y_raw", "param_x_raw"], sort=False)["metric"].mean().reset_index()
    elif agg == "median":
        grouped = valid.groupby(["param_y_raw", "param_x_raw"], sort=False)["metric"].median().reset_index()
    else:
        raise ValueError("agg must be one of 'min', 'mean', 'median'")

    pivot = grouped.pivot(index="param_y_raw", columns="param_x_raw", values="metric")

    try:
        pivot = pivot.reindex(index=y_order, columns=x_order)
    except Exception:
        pass

    return pivot


def area_averaged_heatmap(pivot: pd.DataFrame) -> pd.DataFrame:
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
                 sci: bool = False, sci_sig: int = 4, sci_limits: Tuple[int, int] = (-3, 3),
                 x_numeric: bool = False, y_numeric: bool = False):
    if pivot is None or pivot.empty:
        print("No grid data to plot.")
        return

    print(f"Debug: pivot.columns (before reindex) = {list(pivot.columns)}")
    print(f"Debug: pivot.index (before reindex) = {list(pivot.index)}")

    provided_x = None
    provided_y = None
    if x_order is not None:
        provided_x = [str(v) for v in x_order]
    if y_order is not None:
        provided_y = [str(v) for v in y_order]

    if x_numeric:
        cols_labels = list(pivot.columns)
        vals = []
        for i, lab in enumerate(cols_labels):
            num = _numeric_value(lab)
            vals.append((i, lab, num))
        numeric_sorted = sorted(vals, key=lambda t: (t[2] is None, np.nan if t[2] is None else t[2], t[0]))
        cols = [t[1] for t in numeric_sorted]
        print(f"Debug: x_numeric=True -> numeric-sorted columns = {cols}")
        pivot = pivot.reindex(columns=cols)
    elif provided_x is not None:
        cols = _align_order_with_labels(provided_x, pivot.columns)
        print(f"Debug: requested x_order = {provided_x}")
        print(f"Debug: aligned x columns = {cols}")
        pivot = pivot.reindex(columns=cols)

    if y_numeric:
        rows_labels = list(pivot.index)
        vals = []
        for i, lab in enumerate(rows_labels):
            num = _numeric_value(lab)
            vals.append((i, lab, num))
        numeric_sorted = sorted(vals, key=lambda t: (t[2] is None, np.nan if t[2] is None else t[2], t[0]))
        idx = [t[1] for t in numeric_sorted]
        print(f"Debug: y_numeric=True -> numeric-sorted index = {idx}")
        pivot = pivot.reindex(index=idx)
    elif provided_y is not None:
        idx = _align_order_with_labels(provided_y, pivot.index)
        print(f"Debug: requested y_order = {provided_y}")
        print(f"Debug: aligned y index = {idx}")
        pivot = pivot.reindex(index=idx)

    fig, ax = plt.subplots(figsize=(10, 8))
    data = pivot.values.astype(float)
    x_vals = [str(c) for c in pivot.columns]
    y_vals = [str(r) for r in pivot.index]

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
        try:
            out_parent = Path(out).parent
            if not out_parent.exists():
                out_parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out), dpi=200)
            print(f"Saved heatmap to {out}")
        except Exception as e:
            print(f"Failed to save heatmap to {out}: {e}")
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
# New: Filename & YAML helpers for programmatic saving
# -----------------------
def sanitize_token(s: Optional[str], max_len: int = 200) -> str:
    if s is None:
        return "none"
    out = re.sub(r'[\\/:*?"<>|]+', '-', str(s))
    out = re.sub(r'[\s=,]+', '-', out)
    out = re.sub(r'[^A-Za-z0-9._\-+]', '-', out)
    out = re.sub(r'-{2,}', '-', out)
    out = out.strip('-_.+')
    if len(out) > max_len:
        out = out[:max_len]
    if out == "":
        return "none"
    return out


def read_overrides_from_multirun_yaml(path: Path) -> List[str]:
    try:
        doc = yaml.safe_load(path.open("r", encoding="utf-8"))
    except Exception:
        return []
    overrides = []
    try:
        overrides = doc.get("hydra", {}).get("overrides", {}).get("task", []) or []
    except Exception:
        overrides = []
    out = [str(o) for o in overrides if o is not None]
    return out


def best_value_str_from_series(best_series) -> str:
    try:
        if best_series is None:
            return "nan"
        v = best_series.get("metric", None)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "nan"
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
    if len(fname) > 250:
        fname = fname[:240] + ".png"
    return fname


def save_heatmap_for_multirun(multirun_dir: Path, param_x: Optional[str], param_y: Optional[str], metric: str,
                              file_type: str = "jsonl", agg: str = "min", agg_col_idx: int = 1, agg_field: Optional[str] = "mean",
                              log_color: bool = False, sci: bool = False, sci_sig: int = 4, sci_limits: Tuple[int, int] = (-3, 3),
                              scale: float = 1.0, area_avg: bool = False, x_numeric: bool = False, y_numeric: bool = False,
                              overwrite: bool = False, save_subfolder: Optional[str] = None) -> Optional[Path]:
    """
    Build DataFrame/pivot for the given multirun_dir and save a heatmap PNG into that directory.

    Returns the path to the saved PNG (or JSON summary) or None if nothing was saved.
    """
    if not multirun_dir.exists():
        print(f"save_heatmap_for_multirun: directory does not exist: {multirun_dir}")
        return None

    # read overrides
    multirun_yaml = multirun_dir / "multirun.yaml"
    overrides = []
    if multirun_yaml.exists():
        overrides = read_overrides_from_multirun_yaml(multirun_yaml)

    df = build_dataframe(multirun_dir, param_x or "", param_y or "", metric,
                         file_type=file_type, agg_col_idx=agg_col_idx, agg_field=agg_field)
    if df is None or df.empty:
        print(f"No summary files found under {multirun_dir}")
        return None

    df["metric"] = pd.to_numeric(df["metric"], errors="coerce")
    df["param_x_raw"] = df.get("param_x_raw", df.get("param_x")).apply(lambda v: None if v is None else str(v))
    df["param_y_raw"] = df.get("param_y_raw", df.get("param_y")).apply(lambda v: None if v is None else str(v))

    if scale != 1.0:
        df["metric"] = df["metric"] * scale

    pivot = summarize_grid(df, agg=agg)
    if pivot is None or pivot.empty:
        print("Couldn't build pivot grid - not enough valid data for param_x/param_y/metric.")
        best = find_best(df)
        beststr = best_value_str_from_series(best)
        fname = build_output_filename(multirun_dir, param_x or "param_x", param_y or "param_y", metric, agg, beststr, overrides)
        if save_subfolder:
            out_dir = multirun_dir / save_subfolder
        else:
            out_dir = multirun_dir
        if not out_dir.exists():
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        target = out_dir / fname
        if target.exists() and not overwrite:
            print(f"Skipping (exists): {target}")
            return None
        # Save minimal JSON summary alongside a .png-named-json to indicate result
        try:
            info = {"best_metric": None if best is None else best.get("metric"),
                    "best_path": None if best is None else best.get("path"),
                    "note": "No pivot grid available for heatmap."}
            target_json = target.with_suffix(".json")
            with target_json.open("w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
            print(f"Wrote JSON summary to {target_json}")
            return target_json
        except Exception as e:
            print(f"Failed to write JSON summary: {e}")
            return None

    if area_avg:
        pivot = area_averaged_heatmap(pivot)

    best = find_best(df)
    beststr = best_value_str_from_series(best)

    fname = build_output_filename(multirun_dir, param_x or "param_x", param_y or "param_y", metric, agg, beststr, overrides)
    if save_subfolder:
        out_dir = multirun_dir / save_subfolder
    else:
        out_dir = multirun_dir
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / fname
    if out_path.exists() and not overwrite:
        print(f"Skipping (file exists and overwrite is False): {out_path}")
        return None

    # Determine ordering from multirun.yaml if present (prefer using sweeper.params values for ordering)
    param_values_map = {}
    if multirun_yaml.exists():
        try:
            _, param_values_map = parse_multirun_yaml(multirun_yaml)
        except Exception:
            param_values_map = {}

    x_order = None
    y_order = None
    if param_values_map and param_x in param_values_map:
        x_order = [str(v) for v in param_values_map[param_x]]
    if param_values_map and param_y in param_values_map:
        y_order = [str(v) for v in param_values_map[param_y]]

    metric_for_label = metric
    if scale != 1.0:
        try:
            power = int(np.log10(scale)) if scale != 0 else 0
            if np.isclose(scale, 10 ** power):
                metric_for_label = f"{metric_for_label} (×10^{power})"
            else:
                metric_for_label = f"{metric_for_label} (×{scale:g})"
        except Exception:
            metric_for_label = f"{metric_for_label} (×{scale:g})"

    try:
        plot_heatmap(pivot, param_x or "param_x", param_y or "param_y", metric_for_label,
                     x_order=x_order, y_order=y_order, out=out_path, log_color=log_color,
                     sci=sci, sci_sig=sci_sig, sci_limits=sci_limits,
                     x_numeric=x_numeric, y_numeric=y_numeric)
        return out_path
    except Exception as e:
        print(f"Failed to save heatmap: {e}")
        return None


# -----------------------
# CLI
# -----------------------
def main():
    p = argparse.ArgumentParser(description="Visualize 2D hyperparameter sweep and return best (lowest) metric.")
    # Main options
    p.add_argument("--base", default="outputs/multirun", help="Base path containing multirun dirs or specific multirun folder.")
    p.add_argument("--metric", default="drone0.[LOG-TRAC].tracking.abs_tracking_error", help="Metric to visualize / minimize.")

    # Run selection
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--n-before", type=int, default=0, help="Select the N-th run before the latest (0 = latest).")
    sel.add_argument("--run-name", type=str, default=None, help="Select run by name substring.")

    # Data options
    p.add_argument("--agg_field", type=str, default="mean", help="When reading stats-summary-aggregated.csv, pick this column name (case-insensitive).")
    p.add_argument("--agg", choices=["min", "mean", "median"], default="min", help="Agg function if multiple runs per cell")
    p.add_argument("--agg_col", type=int, default=2, help="When reading stats-summary-aggregated.csv, pick this CSV column (1-based).")

    # Plotting options
    p.add_argument("--log_color", action="store_true", help="Use a logarithmic color scale for the heatmap.")
    p.add_argument("--out", default=None, help="Output image file path for heatmap (PNG). If omitted, opens plot window.")
    p.add_argument("--scale", type=float, default=1.0, help="Multiply all metric values by this factor before plotting and finding best run.")
    p.add_argument("--area_avg", action="store_true", help="Visualize map and report minimum for area (cell+neighbors) averaged metric.")

    # Numeric sorting axis (helpfull named data)
    p.add_argument("--x_numeric_sort", action="store_true", help="Strip letters from X axis labels and sort X axis numerically (useful for '10s','100s').")
    p.add_argument("--y_numeric_sort", action="store_true", help="Strip letters from Y axis labels and sort Y axis numerically.")

    # Sci notation
    p.add_argument("--sci", action="store_true",help="Format axis tick labels and cell annotations using scientific notation.")
    p.add_argument("--sci_sig", type=int, default=4, help="Number of significant digits when formatting annotations in scientific notation.")
    p.add_argument("--sci_limits", nargs=2, type=int, default=[-3, 3],help="Two ints (min max) for scilimits used by matplotlib ticklabel_format (default: -3 3).")

    # Other
    p.add_argument("--file", choices=["jsonl", "csv"], default="jsonl", help="Which summary file type to prefer.")
    p.add_argument("--list", action="store_true", help="List candidate multirun dirs, detected sweep parameters and available metric keys.")

    # Parsing inputs
    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    # Selecting run
    selected = None
    if args.run_name is not None:
        selected = Path(base, args.run_name)
    else:
        candidates = list_multirun_dirs(base)
        print(f'candidate runs: {candidates}')
        if not candidates:
            return
        if args.n_before < 0 or args.n_before >= len(candidates):
            return
        selected = candidates[args.n_before]
    print(f"Selected run: {selected.name}")

    if selected is None:
        if args.run_name:
            print(f"No multirun directory under {base} matched run-name '{args.run_name}'.")
        else:
            print(f"No multirun directory found under {base} for n-before={args.n_before}.")
        return

    # Parsing sweep parameters
    multirun_path = selected / "multirun.yaml"
    ordered_params: List[str] = []
    param_values_map: Dict[str, List[Any]] = {}
    try:
        ordered_params, param_values_map = parse_multirun_yaml(multirun_path)
        print(f"Found multirun.yaml at {multirun_path}; detected ordered params from YAML: {ordered_params}")
    except Exception as e:
        print(f"Failed to parse multirun.yaml: {e}")

    param_x = ordered_params[0]
    param_y = ordered_params[1]
    print(f"Auto-selected swept parameters from multirun.yaml: param_x={param_x}, param_y={param_y}")

    agg_col_idx = max(0, args.agg_col - 1)
    agg_field = args.agg_field

    df = build_dataframe(selected, param_x or "", param_y or "", args.metric, file_type=args.file, agg_col_idx=agg_col_idx, agg_field=agg_field)
    if df.empty:
        print("No summary files found under selected multirun path.")
        return

    # Ensure metric numeric and create raw string columns for ordering
    df["metric"] = pd.to_numeric(df["metric"], errors="coerce")
    df["param_x_raw"] = df.get("param_x_raw", df.get("param_x")).apply(lambda v: None if v is None else str(v))
    df["param_y_raw"] = df.get("param_y_raw", df.get("param_y")).apply(lambda v: None if v is None else str(v))
    df["param_x_num"] = df.get("param_x").apply(try_numeric)
    df["param_y_num"] = df.get("param_y").apply(try_numeric)

    orig_count = len(df)
    df_valid = df.dropna(subset=["param_x_raw", "param_y_raw", "metric"])
    dropped = orig_count - len(df_valid)
    if dropped > 0:
        print(f"Warning: {dropped} runs missing param_x/param_y/metric were ignored for grid aggregation; they remain in the full table.")

    metric_scale = args.scale
    metric_scale_suffix = ""
    if metric_scale != 1.0:
        power = int(np.log10(metric_scale)) if metric_scale != 0 else 0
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

    # Determine axis order using param_values_map from multirun.yaml if available
    x_order = None
    y_order = None
    if param_values_map and param_x in param_values_map:
        x_order = [str(v) for v in param_values_map[param_x]]
    if param_values_map and param_y in param_values_map:
        y_order = [str(v) for v in param_values_map[param_y]]

    out_path = Path(args.out) if args.out else None
    sci_limits_tuple = (args.sci_limits[0], args.sci_limits[1])

    metric_for_label = args.metric + metric_scale_suffix
    plot_heatmap(pivot, param_x or "param_x", param_y or "param_y", metric_for_label,
                 x_order=x_order, y_order=y_order, out=out_path, log_color=args.log_color,
                 sci=args.sci, sci_sig=args.sci_sig, sci_limits=sci_limits_tuple,
                 x_numeric=args.x_numeric_sort, y_numeric=args.y_numeric_sort)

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