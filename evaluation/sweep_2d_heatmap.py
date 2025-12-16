from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from matplotlib.colors import LogNorm, SymLogNorm

# -----------------------
# Optional dependency check
# -----------------------
try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False

# -----------------------
# Filesystem helpers
# -----------------------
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
    # -----------------------
    # Summary-file discovery
    # -----------------------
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
# Multirun YAML parsing
# -----------------------
def clean_after_last_dot(s: str) -> str:
    """
    Return the substring after the last dot in s.
    If there is no dot, return s unchanged.

    Examples:
    - "controller.lambda_g" -> "lambda_g"
    - "controller.sampling=random" -> "sampling=random"
    - "+hydra=sweep_gamma" -> "+hydra=sweep_gamma" (no dot -> unchanged)
    """
    if s is None:
        return s
    idx = s.rfind('.')
    return s[idx + 1:] if idx != -1 else s

def clean_list_after_last_dot(items: Iterable[str]) -> List[str]:
    """Apply clean_after_last_dot to every string in items and return a list."""
    return [clean_after_last_dot(i) for i in items]

def parse_multirun_yaml(path: Path) -> Tuple[List[str], List[List[Any]], List[str]]:
    """
    Returns:
      - ordered list of param names (as strings)
      - order list of variable names
      - list of ordered values for each param (list of lists). Each inner list
        preserves the sweep order as found in multirun.yaml.
      - list of override strings (cleaned)
    """
    with path.open("r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    sweep = doc['hydra']['sweeper']['params']
    if sweep is None:
        raise ValueError(f"No sweep parameters found in {path}. Make sure the sweep is performed with a +hydra.sweep=... override. command")

    # preserve order of keys and values
    xy_param = list(sweep.keys())
    # ensure each param's values are returned as a list (preserve order)
    xy_vals = []
    for name in xy_param:
        v = sweep.get(name)
        if isinstance(v, list):
            xy_vals.append(v)
        else:
            # single scalar -> wrap into list
            xy_vals.append([v])

    xy_vals = [[tok.strip() for s in inner for tok in s.split(',')] for inner in xy_vals]
    xy_names = clean_list_after_last_dot(xy_param)

    overrides = doc['hydra'].get('overrides', {}).get('task', [])
    overrides = clean_list_after_last_dot(overrides)
    return xy_param, xy_names, xy_vals, overrides

def _attempt_conversion(vals)->list[Any]:
    try:
        return [float(x) for x in vals]
    except:
        return vals

def build_dataframe(base: Path, xy_param, xy_vals, metric: str, agg_field: Optional[str] = "mean") -> pd.DataFrame:
    """
    Build dataframe of runs. For each run, prefer reading the Hydra run config YAML
    (flattened) to obtain parameter values (e.g. controller.lambda_g).

    If x_order_raw and/or y_order_raw are provided they are used to set the ordered
    categorical categories for the corresponding 'param_x_raw'/'param_y_raw' columns.
    This ensures later pivot/plotting preserves the original sweep order.
    """

    # Attempting to convert data to floats to match config values
    index = _attempt_conversion(xy_vals[0])
    columns = _attempt_conversion(xy_vals[1])

    # Create empty data structure
    pivot = pd.DataFrame(
        np.nan,
        index=list(reversed(columns)),
        columns=index, #reversing to match visual order
        dtype=float)

    # -----------------------
    # Find summary files and iterate
    # -----------------------
    files = find_summary_files(base)
    rows = []
    for f in files:
        # Retrieving Data value
        df = pd.read_csv(f) # read the csv
        data = df.loc[df['metric'] == metric]
        if data.empty:
            # handle missing metric
            #raise KeyError(f"Metric '{metric}' not found in dataframe")
            print(f"Metric '{metric}' not found in dataframe")
            value = np.nan
        else:
            value = pd.to_numeric(data[agg_field],errors='coerce').squeeze()

        # Retrieving sweep parameters
        run_folder = f.parent.parent
        config_path = Path(run_folder,'.hydra/config.yaml')
        with config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        x = get_by_path(config, xy_param[0])
        y = get_by_path(config, xy_param[1])

        # writing data
        pivot.loc[y, x] = value

    return pivot

def get_by_path(d, path, sep='.'):
    """Return value at dot-separated path from nested dict d. Raises KeyError if not found."""
    cur = d
    for seg in path.split(sep):
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            raise KeyError(f"Path '{path}' not found at segment '{seg}'")
    return cur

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


def format_metric_label(metric: str, scale: float) -> str:
    """Return a metric label with optional scale suffix, centralizing formatting logic."""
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
    return metric_for_label

def _sanitize_filename(s: str) -> str:
    """Make a string safe for filenames."""
    s = str(s)
    s = s.replace(" ", "_")
    s = s.replace("/", "_")
    s = s.replace("\\", "_")
    s = s.replace(":", "-")
    s = s.replace(";", "_")
    s = s.replace(",", "_")
    s = s.replace("'", "")
    s = s.replace('"', '')
    s = s.replace("(", "_")
    s = s.replace(")", "_")
    s = re.sub(r'[^A-Za-z0-9_\-\.=]', '_', s)
    return s

def _overrides_to_str(overrides: List[str]) -> str:
    """Turn list of override strings into a compact filename-safe representation."""
    if not overrides:
        return "default"
    parts = []
    for ov in overrides:
        # keep key=value if present, otherwise just the flag
        if "=" in ov:
            k, v = ov.split("=", 1)
            parts.append(f"{k}={v}")
        else:
            parts.append(ov)
    return "__".join(_sanitize_filename(p) for p in parts)

def _out_path_handler(args, xy_name: list[str], overrides: List[str], run_path: Path) -> Optional[Path]:
    """"Creates a name for the plot based on the metric, sweep parameter and overrides.

    Returns the path to the PNG file (or None).
    """
    if args.save_plot:
        # using given output name
        if args.save_name is not None:
            return Path(run_path, args.save_name)
        else:
            metric = clean_after_last_dot(args.metric)
            ov = _overrides_to_str(overrides)
            name = f'{xy_name[0]}-{xy_name[1]}-{metric}-{ov}.png'
            return Path(run_path, name)
    else:
        return None


def plot_heatmap(pivot: pd.DataFrame, param_x: str, param_y: str, metric: str,
                 out: Optional[Path] = None, log_color: bool = False,
                 sci: bool = False, sci_sig: int = 4, sci_limits: Tuple[int, int] = (-3, 3)):
    # -----------------------
    # Plot grid to heatmap with many display options
    # -----------------------
    if pivot is None or pivot.empty:
        print("No grid data to plot.")
        return

    print(f"Debug: pivot.index = x = {list(pivot.index)}")
    print(f"Debug: pivot.columns = y = {list(pivot.columns)}")


    # ----------------------
    # Start plotting
    # ----------------------
    fig, ax = plt.subplots(figsize=(8, 6))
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
            print(out)
            out_parent = Path(out).parent
            if not out_parent.exists():
                out_parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out), dpi=400)
            print(f"Saved heatmap to {out}")
        except Exception as e:
            print(f"Failed to save heatmap to {out}: {e}")
    else:
        plt.show()
    plt.close(fig)

# -----------------------
# CLI
# -----------------------
def build_arg_parser():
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

    # Plotting options
    p.add_argument("--log_color", action="store_true", help="Use a logarithmic color scale for the heatmap.")
    p.add_argument("--save_plot", default=True, help="If set to true, output is saved instead of shown in plot window")
    p.add_argument("--save_name", default=None, help="sets output name, overrides default")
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
    p.add_argument("--save_table", default=True, action="store_true", help="Save long-form table (CSV + XLSX) alongside the image.")

    return p

def _parse_overrides_to_dict(overrides: List[str]) -> Dict[str, Any]:
    """Parse list of override strings into a dict {key: value}.

    - If override contains '=', split into key/value.
    - Otherwise treat the whole string as a flag with value True.
    """
    d: Dict[str, Any] = {}
    for ov in overrides:
        if "=" in ov:
            k, v = ov.split("=", 1)
            d[k] = v
        else:
            d[ov] = True
    return d

def main():
    p = build_arg_parser()
    args = p.parse_args()

    base = Path(args.base)
    if not base.exists():
        print("Base path does not exist:", base)
        return

    # -----------------------
    # Selecting run
    # -----------------------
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

    # -----------------------
    # Parsing sweep parameters
    # -----------------------
    multirun_path = selected / "multirun.yaml"
    xy_param, xy_name, xy_vals, overrides = parse_multirun_yaml(multirun_path)

    print(f"Found swept parameters from multirun.yaml: param_x={xy_name[0]}, param_y={xy_name[1]}")

    agg_field = args.agg_field

    # -----------------------
    # Loading data from multirun
    # -----------------------
    pivot = build_dataframe(selected, xy_param, xy_vals, args.metric, agg_field=agg_field)

    # apply scale (before any averaging/plotting)
    if args.scale != 1.0:
        try:
            pivot = pivot.astype(float) * float(args.scale)
            print(f"Applied scale factor {args.scale} to metric values.")
        except Exception as e:
            print(f"Warning: failed to apply scale {args.scale} to pivot: {e}")

    # Plotting
    if getattr(args, "area_avg", False):
        pivot = area_averaged_heatmap(pivot)
        print("Note: Using area-averaged heatmap for visualization and minima search.")

    out_path = _out_path_handler(args, xy_name, overrides, selected)
    sci_limits_tuple = (args.sci_limits[0], args.sci_limits[1])

    metric_label = clean_after_last_dot(args.metric)
    plot_heatmap(pivot, xy_name[0], xy_name[1], metric_label,
                 out=out_path, log_color=args.log_color,
                 sci=args.sci, sci_sig=args.sci_sig, sci_limits=sci_limits_tuple,)

    # -----------------------
    # Save table (CSV + XLSX) if requested (or if saving plot, save next to it)
    # -----------------------
    save_table = getattr(args, "save_table", True)
    if save_table:
        # Convert pivot to long form: param_x, param_y, metric
        try:
            # pivot.index -> param_y values, pivot.columns -> param_x values
            df_long = pivot.stack(dropna=False).reset_index()
            df_long.columns = [xy_name[1], xy_name[0], metric_label]
            # parse overrides and add as columns
            ov_dict = _parse_overrides_to_dict(overrides)
            for k, v in ov_dict.items():
                # sanitized column names
                colname = _sanitize_filename(k)
                df_long[colname] = v

            # determine output paths
            if out_path is not None:
                xlsx_path = out_path.with_suffix(".xlsx")
            else:
                # create default names in run folder
                ov = _overrides_to_str(overrides)
                base_name = f"{xy_name[0]}-{xy_name[1]}-{metric_label}-{ov}"
                xlsx_path = Path(selected, _sanitize_filename(base_name) + ".xlsx")

            # ensure directories exist
            xlsx_path.parent.mkdir(parents=True, exist_ok=True)
            # save XLSX (if pandas supports it)
            try:
                df_long.to_excel(xlsx_path, index=False)
                print(f"Saved Excel table to {xlsx_path}")
            except Exception as e:
                print(f"Failed to save Excel to {xlsx_path}: {e}")

        except Exception as e:
            print(f"Failed to build and save table: {e}")

    # The best-run reporting / filename injection has been removed as requested.

if __name__ == "__main__":
    main()