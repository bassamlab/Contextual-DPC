"""
Sampling routines returning selected column indices (np.ndarray of ints).
This file implements the samplers; path_distance_sampling accepts an arbitrary
spread_func (callable) so callers (selection) can resolve the distribution via cfg.

Visualization and diagnostics:
- Each sampler accepts debug: bool, outdir: Optional[str], and viz_once: bool.
  If viz_once is True the samplers will create at most one visualization file
  set inside outdir/visualizations; subsequent visualization requests will be
  skipped via a sentinel file (outdir/visualizations/.visualization_done).
- Plots focus on distances/scores and selection behavior. Data are sorted by
  distance (rank) so the spread shape is independent of original indices.
- Two PNGs are saved per invocation: a global view and a zoomed-in view (first
  portion of sorted ranks) to show the shape.
- The cumulative percentage plots now use a split axis (two stacked axes)
  for the cumulative percentage so you get both a full-range view (0..100)
  and a zoomed-in, autoscaled view of the region where the data lie. This
  makes the cumsum easier to inspect while preserving global context.
- Only PNGs are produced (no CSV/NPZ) to reduce IO overhead.
"""
from typing import Optional, Callable, Tuple, Dict, Any
from pathlib import Path
import re

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

import logging

from util.visualize import plot_selection

topic = 'trajectory_sampling'

# todo refscore is an redundant option with scale, remove refscore to lower parameters

def _vstack_if_needed(
    *matrices: Optional[NDArray[np.float64]],
) -> NDArray[np.float64]:
    mats = [m for m in matrices if m is not None]
    if len(mats) == 0:
        raise ValueError("At least one matrix must be provided to vstack helper.")
    return np.vstack(mats)


def _next_numbered_base(outdir: Path, prefix: str, width: int = 4) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    pattern = f"{prefix}_*"
    existing = sorted(outdir.glob(pattern))
    max_n = -1
    regex = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    for p in existing:
        name = p.name
        stem = Path(name).stem
        m = regex.match(stem)
        if m:
            try:
                n = int(m.group(1))
                if n > max_n:
                    max_n = n
            except Exception:
                continue
    next_n = max_n + 1
    base = outdir / f"{prefix}_{str(next_n).zfill(width)}"
    return base


def _save_plots(out_base: Path, arrays: Dict[str, Any], prefix: str, zoom_n: Optional[int] = None) -> None:
    """
    Save PNGs: global and zoomed views. Refactored to reuse plotting code and to
    plot only the "% chosen (cumulative of total)" line (no "% not chosen").

    Produces up to four files:
      - {out_base}.png                : global vs rank
      - {out_base}.zoom.png           : zoom vs rank (first zoom_n ranks)
      - {out_base}.by_distance.png    : global vs distance (x-axis = distance)
      - {out_base}.by_distance.zoom.png : zoom vs distance

    The cumulative percentage is always computed relative to the TOTAL number
    of trajectories (N), so zoom plots still show cumulative% of the total.
    """
    try:
        import matplotlib.pyplot as plt  # lazy import so matplotlib is optional
    except Exception:
        plt = None

    if plt is None:
        print("Warning: matplotlib not available; skipping diagnostic plots.")
        return

    # pick the main y to show: prefer 'distances', then 'normalized', then 'scores'
    if arrays.get("distances") is not None:
        y = np.asarray(arrays["distances"], dtype=float)
        y_label = "distance"
    elif arrays.get("normalized") is not None:
        y = np.asarray(arrays["normalized"], dtype=float)
        y_label = "normalized_distance"
    elif arrays.get("scores") is not None:
        y = np.asarray(arrays["scores"], dtype=float)
        y_label = "score"
    else:
        # nothing meaningful to plot
        return

    # scores may be present separately (spread function output)
    scores = np.asarray(arrays.get("scores"), dtype=float) if arrays.get("scores") is not None else None
    sel_mask = (
        np.asarray(arrays.get("selected_mask"), dtype=bool)
        if arrays.get("selected_mask") is not None
        else np.zeros(y.size, dtype=bool)
    )
    extra_text = arrays.get("extra_text", "")

    N = y.size
    ranks = np.arange(N)

    # Normalize scores globally (use same normalization for global and zoom)
    if scores is not None:
        sc = scores.astype(float)
        sc_min = np.min(sc)
        sc_ptp = np.ptp(sc)
        if sc_ptp > 0:
            sc_norm_full = (sc - sc_min) / sc_ptp
        else:
            sc_norm_full = np.clip(sc, 0.0, 1.0)
    else:
        sc_norm_full = None

    # Compute cumulative percentage chosen relative to TOTAL # trajectories:
    cum_selected = np.cumsum(sel_mask.astype(int))
    pct_chosen_cumulative = (cum_selected / cum_selected[-1]) * 100.0

    # helper to build and save a "3-row" figure
    def _build_and_save(
        x,
        y_plot,
        sel,
        sc_norm,
        pct_chosen,
        out_path: Path,
        title: str,
        xlabel: str,
        show_zoom_legend: bool = True,
    ):
        try:
            fig = plt.figure(figsize=(10, 8))
            gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.25)

            ax_top = fig.add_subplot(gs[0, 0])
            ax_mid = fig.add_subplot(gs[1, 0], sharex=ax_top)

            # Top: main curve
            ax_top.plot(x, y_plot, linestyle="-", marker=".", markersize=4, alpha=0.9, label=y_label)
            if sel.any():
                ax_top.scatter(x[sel], y_plot[sel], color="red", s=50, marker="*", label="selected")
            ax_top.set_xlabel(xlabel)
            ax_top.set_ylabel(y_label)
            ax_top.set_title(title)
            ax_top.grid(True)

            # Overlay normalized spread score (global normalization) if present
            if sc_norm is not None:
                ax2 = ax_top.twinx()
                ax2.plot(x, sc_norm, linestyle="--", color="tab:green", alpha=0.9, label="spread score (norm)")
                ax2.set_ylabel("spread score (normalized 0..1)")
                # combined legend
                lines, labels = ax_top.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax_top.legend(lines + lines2, labels + labels2, loc="best", fontsize="small")
            else:
                ax_top.legend(loc="best", fontsize="small")

            if extra_text:
                ax_top.text(0.01, 0.98, str(extra_text), transform=ax_top.transAxes, va="top", ha="left", fontsize=8)

            # Mid: autoscaled cumulative to data range (zoomed-in)
            if pct_chosen.size > 0:
                vmin = np.nanmin(pct_chosen)
                vmax = np.nanmax(pct_chosen)
                # add small margin
                margin = max(1.0, 0.05 * (vmax - vmin)) if vmax > vmin else 1.0
                mid_ylim_low = max(0.0, vmin - margin)
                mid_ylim_high = min(100.0, vmax + margin)
            else:
                mid_ylim_low, mid_ylim_high = 0.0, 100.0

            ax_mid.plot(x, pct_chosen, color="tab:red", label="% chosen (cumulative of total)")
            ax_mid.set_ylabel("percentage [%] (zoom)")
            ax_mid.set_ylim(mid_ylim_low, mid_ylim_high)
            ax_mid.grid(True, axis="y")
            if show_zoom_legend:
                ax_mid.legend(loc="best", fontsize="small")

            fig.tight_layout()
            fig.savefig(str(out_path), dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"Warning: failed to save diagnostic plot {out_path}: {e}")

    # --- GLOBAL FIGURE (vs rank) ---
    _build_and_save(
        x=ranks,
        y_plot=y,
        sel=sel_mask,
        sc_norm=sc_norm_full,
        pct_chosen=pct_chosen_cumulative,
        out_path=out_base.with_suffix(".png"),
        title=f"{prefix} — distance & spread (global, vs rank)",
        xlabel="rank (sorted by distance)",
    )

    # --- ZOOM FIGURE (first zoom_n ranks, vs rank) ---
    if zoom_n is None:
        zoom_n = min(max(20, int(0.1 * N)), 200, N)
    zoom_n = min(max(1, int(zoom_n)), N)

    zoom_y = y[:zoom_n]
    zoom_ranks = np.arange(zoom_n)
    zoom_sel_mask = sel_mask[:zoom_n]
    zoom_sc_norm = sc_norm_full[:zoom_n] if sc_norm_full is not None else None

    # zpct_chosen_cumulative is cumulative of selected in zoom but still relative to TOTAL N
    zcum_selected = np.cumsum(zoom_sel_mask.astype(int))
    zpct_chosen_cumulative = (zcum_selected / float(N)) * 100.0

    _build_and_save(
        x=zoom_ranks,
        y_plot=zoom_y,
        sel=zoom_sel_mask,
        sc_norm=zoom_sc_norm,
        pct_chosen=zpct_chosen_cumulative,
        out_path=out_base.with_suffix(".zoom.png"),
        title=f"{prefix} — distance & spread (zoom, vs rank 0..{zoom_n - 1})",
        xlabel="rank (sorted by distance)",
    )

    # --- ADDITIONAL FIGURES: same content but plotted vs distance (x-axis = distance) ---
    x_by_distance = np.asarray(arrays.get("distances"), dtype=float) if arrays.get("distances") is not None else y.copy()

    # global by-distance
    _build_and_save(
        x=x_by_distance,
        y_plot=y,
        sel=sel_mask,
        sc_norm=sc_norm_full,
        pct_chosen=pct_chosen_cumulative,
        out_path=out_base.with_suffix(".by_distance.png"),
        title=f"{prefix} — distance & spread (global, vs distance)",
        xlabel="distance (sorted)",
    )

    # zoom by-distance (first zoom_n)
    zx = x_by_distance[:zoom_n]
    zy = y[:zoom_n]
    zsel = sel_mask[:zoom_n]
    zsc = sc_norm_full[:zoom_n] if sc_norm_full is not None else None
    zpct_chosen_cumulative_by_dist = pct_chosen_cumulative[:zoom_n]

    _build_and_save(
        x=zx,
        y_plot=zy,
        sel=zsel,
        sc_norm=zsc,
        pct_chosen=zpct_chosen_cumulative_by_dist,
        out_path=out_base.with_suffix(".by_distance.zoom.png"),
        title=f"{prefix} — distance & spread (zoom, vs distance)",
        xlabel="distance (sorted)",
    )


def _save_diagnostics(outdir: Optional[str], prefix: str, arrays: dict, viz_once: bool = False) -> None:
    """
    Save diagnostics into outdir/visualizations with a base name prefix_{NNNN}.
    If viz_once is True, skip saving if sentinel file exists; otherwise, after
    saving create the sentinel so subsequent calls will be skipped.
    """
    if outdir is None:
        return
    outdir_p = Path(outdir)
    viz_dir = outdir_p / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    sentinel = viz_dir / ".visualization_done"
    if viz_once and sentinel.exists():
        # already produced the one allowed visualization in this outdir
        return

    base = _next_numbered_base(viz_dir, prefix, width=4)

    # Save plots (global + zoom + by-distance)
    #try:
    #    _save_plots(base, arrays, prefix)
    #except Exception as e:
    #    print(f"Warning: failed to save plots for {base}: {e}")

    # create sentinel if requested
    try:
        if viz_once:
            sentinel.touch(exist_ok=True)
    except Exception:
        # non-fatal if we cannot create sentinel
        pass


# ---------- New: unified distance computation (default) ----------
def _default_stacked_distance(
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    reference_future: NDArray[np.float64],
    weight_matrix: Optional[NDArray[np.float64]] = None,
    *,
    debug: bool = False,
) -> NDArray[np.float64]:
    """
    Default distance calculation used by both contextual and path sampling.

    Behavior matches the previous path_distance_sampling logic:
      - subtract initial_outputs from past, reference_future from future
      - apply channel / per-row weights (support 1D channel vector, diagonal 2D, or per-row 1D)
      - stack diffs (past above future) and compute L2 norm per column

    Returns an array of non-negative distances of shape (N,).
    """
    log = logging.getLogger(topic)
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    if N != N2:
        raise ValueError("Mismatched column count between past and future")
    if initial_outputs.ndim != 1:
        raise ValueError("initial_outputs must be 1D")
    if reference_future.ndim != 1:
        raise ValueError("reference_future must be 1D")

    # weight handling (support 1D channel, diagonal 2D, or per-row weights)
    if weight_matrix is None:
        weights = np.ones(Df)
    else:
        # 1D channel vector (repeated per temporal block)
        if weight_matrix.ndim == 1:
            channel_weights = weight_matrix
            if Df % channel_weights.shape[0] != 0:
                # if the 1D vector's length equals Df then it's treated as per-row weights
                if channel_weights.shape[0] == Df:
                    weights = channel_weights
                else:
                    raise ValueError("weight vector length must divide the number of rows in output_matrix_future")
            else:
                Tp = Df // channel_weights.shape[0]
                weights = np.tile(channel_weights, Tp)
        # square diagonal matrix passed (extract diagonal)
        elif weight_matrix.ndim == 2 and weight_matrix.shape[0] == weight_matrix.shape[1]:
            channel_weights = np.diag(weight_matrix)
            if Df % channel_weights.shape[0] != 0:
                raise ValueError("diagonal weight size must divide number of rows in output_matrix_future")
            Tp = Df // channel_weights.shape[0]
            weights = np.tile(channel_weights, Tp)
        # per-row weights
        elif weight_matrix.ndim == 1 and weight_matrix.shape[0] == Df:
            weights = weight_matrix
        else:
            raise ValueError("weight_matrix must be 1D channel vector, a square diagonal matrix, or a per-row 1D vector of length Df")

    # Paster differenes
    diffs_p = output_matrix_past - initial_outputs[:, None]
    dists_p = np.linalg.norm(diffs_p, axis=0)

    # Apply weights per-row to future diffs
    diffs_f = (output_matrix_future - reference_future[:, None]) * weights[:, None]
    dists_f = np.linalg.norm(diffs_f, axis=0)

    dists_p_norm = (dists_p - np.mean(dists_p)) / (np.std(dists_p) + 1e-12)
    dists_f_norm = (dists_f - np.mean(dists_f)) / (np.std(dists_f) + 1e-12)
    dists = dists_p_norm + dists_f_norm

    log.debug(
        "_default_stacked_distance: N=%d mean=%.4f std=%.4f min=%.4f max=%.4f",
        dists.size, float(dists.mean()), float(dists.std()),
        float(dists.min()), float(dists.max())
    )

    return dists

def _euclidean_distance_weighted(
    input_matrix_past: NDArray[np.float64],
    input_matrix_future: NDArray[np.float64],
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_inputs: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    input_reference: Optional[NDArray[np.float64]] = None,
    output_reference: Optional[NDArray[np.float64]] = None,
    input_weight_matrix: Optional[NDArray[np.float64]] = None,
    output_weight_matrix: Optional[NDArray[np.float64]] = None,
    *,
    debug: bool = False,
    future_weight: float = 1.0,
) -> NDArray[np.float64]:
    """
    Default distance calculation used by both contextual and path sampling.

    Computes distances for four components:
      1) past inputs   vs initial_inputs
      2) past outputs  vs initial_outputs
      3) future inputs vs input_reference   (weighted per-row)
      4) future outputs vs output_reference (weighted per-row)

    For each component:
      - compute L2 norm per column
      - z-score normalize across columns
    Final distance = sum of the (available) normalized component distances.

    Notes:
      - input_reference/output_reference may be None -> treated as zero vectors
      - input_weight_matrix/output_weight_matrix may be None -> treated as identity (ones)
      - weights are applied ONLY to future diffs (inputs + outputs)
      - all matrices must share the same number of columns N
    """
    log = logging.getLogger(topic)

    Ui_p, N = input_matrix_past.shape
    Ui_f, N2 = input_matrix_future.shape
    Yo_p, N3 = output_matrix_past.shape
    Yo_f, N4 = output_matrix_future.shape
    if not (N == N2 == N3 == N4):
        raise ValueError("Mismatched column count between input/output past/future matrices")

    if initial_inputs.ndim != 1 or initial_inputs.shape[0] != Ui_p:
        raise ValueError("initial_inputs must be 1D and match the row count of input_matrix_past")
    if initial_outputs.ndim != 1 or initial_outputs.shape[0] != Yo_p:
        raise ValueError("initial_outputs must be 1D and match the row count of output_matrix_past")

    # --- build per-row weights for future inputs ---
    if input_weight_matrix is None:
        input_weights = np.ones(Ui_f, dtype=np.float64)
    else:
        input_weight_matrix = np.asarray(input_weight_matrix, dtype=np.float64)
        if input_weight_matrix.ndim == 1:
            w = np.asarray(input_weight_matrix, dtype=np.float64)
            if Ui_f % w.shape[0] != 0:
                if w.shape[0] == Ui_f:
                    input_weights = w
                else:
                    raise ValueError("input weight vector length must divide Ui_f or equal Ui_f")
            else:
                Tp = Ui_f // w.shape[0]
                input_weights = np.tile(w, Tp)
        elif input_weight_matrix.ndim == 2 and input_weight_matrix.shape[0] == input_weight_matrix.shape[1]:
            w = np.diag(np.asarray(input_weight_matrix, dtype=np.float64))
            if Ui_f % w.shape[0] != 0:
                raise ValueError("input diagonal weight size must divide Ui_f")
            Tp = Ui_f // w.shape[0]
            input_weights = np.tile(w, Tp)
        else:
            raise ValueError("input_weight_matrix must be 1D (channel or per-row) or a square diagonal matrix")

    # --- build per-row weights for future outputs ---
    if output_weight_matrix is None:
        output_weights = np.ones(Yo_f, dtype=np.float64)
    else:
        output_weight_matrix = np.asarray(output_weight_matrix, dtype=np.float64)
        if output_weight_matrix.ndim == 1:
            w = np.asarray(output_weight_matrix, dtype=np.float64)
            if Yo_f % w.shape[0] != 0:
                if w.shape[0] == Yo_f:
                    output_weights = w
                else:
                    raise ValueError("output weight vector length must divide Yo_f or equal Yo_f")
            else:
                Tp = Yo_f // w.shape[0]
                output_weights = np.tile(w, Tp)
        elif output_weight_matrix.ndim == 2 and output_weight_matrix.shape[0] == output_weight_matrix.shape[1]:
            w = np.diag(np.asarray(output_weight_matrix, dtype=np.float64))
            if Yo_f % w.shape[0] != 0:
                raise ValueError("output diagonal weight size must divide Yo_f")
            Tp = Yo_f // w.shape[0]
            output_weights = np.tile(w, Tp)
        else:
            raise ValueError("output_weight_matrix must be 1D (channel or per-row) or a square diagonal matrix")

    # --- component distances: past inputs ---
    diffs_u_p = (input_matrix_past - initial_inputs[:, None])# * input_weights[:, None]
    dists_u_p = np.linalg.norm(diffs_u_p, axis=0)

    # --- component distances: past outputs ---
    diffs_y_p = (output_matrix_past - initial_outputs[:, None])# * output_weights[:, None]
    dists_y_p = np.linalg.norm(diffs_y_p, axis=0)

    # --- component distances: future inputs (weighted) ---
    dists_u_f = np.zeros(N, dtype=np.float64)
    if input_reference is not None:
        diffs_u_f = (input_matrix_future - input_reference[:, None])# * input_weights[:, None]
        dists_u_f = np.linalg.norm(diffs_u_f, axis=0)

    # --- component distances: future outputs (weighted) ---
    dists_y_f = np.zeros(N, dtype=np.float64)
    if output_reference is not None:
        diffs_y_f = (output_matrix_future - output_reference[:, None])# * output_weights[:, None]
        dists_y_f = np.linalg.norm(diffs_y_f, axis=0)


    # combine inputs and outputs
    dists_past = dists_y_p + dists_u_p
    dists_future = dists_y_f + dists_u_f

    # z-score normalize each component
    eps = 1e-12
    dists_past = (dists_past - np.mean(dists_past)) / (np.std(dists_past) + eps)
    dists_future = (dists_future - np.mean(dists_future)) / (np.std(dists_future) + eps)

    # future_weight: weight of the future-vs-reference part relative to the past-vs-initial part (1 = equal; 0 = select
    # by the fit to the current initial window only)
    dists = dists_past + future_weight * dists_future

    log.debug(
        "_default_stacked_distance: N=%d mean=%.4f std=%.4f min=%.4f max=%.4f",
        dists.size, float(dists.mean()), float(dists.std()),
        float(dists.min()), float(dists.max())
    )

    return dists


# ---------- sampler implementations (unchanged behaviour except unified distance usage) ----------
def random_sampling(
    full_input_matrix_past: NDArray[np.float64],
    full_output_matrix_past: NDArray[np.float64],
    full_input_matrix_future: NDArray[np.float64],
    full_output_matrix_future: NDArray[np.float64],
    num_columns_to_sample: int,
    *,
    debug: bool = False,
    outdir: Optional[str] = None,
    viz_once: bool = False,
    seed: Optional[int] = None,
) -> NDArray[np.int_]:
    stacked = _vstack_if_needed(
        full_input_matrix_past,
        full_output_matrix_past,
        full_input_matrix_future,
        full_output_matrix_future,
    )
    num_cols = stacked.shape[1]
    if num_columns_to_sample > num_cols:
        raise ValueError("num_columns_to_sample cannot exceed available columns.")
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    selected = rng.choice(num_cols, size=num_columns_to_sample, replace=False)
    selected = np.sort(selected)

    if debug and outdir is not None:
        distances = np.zeros(num_cols, dtype=float)
        sorted_idx = np.argsort(distances)
        sorted_distances = distances[sorted_idx]
        normalized = sorted_distances.copy()
        pos = np.empty(num_cols, dtype=int)
        pos[sorted_idx] = np.arange(num_cols)
        selected_positions = pos[selected]
        selected_mask = np.zeros(num_cols, dtype=bool)
        selected_mask[selected_positions] = True

        arrays = {
            "distances": sorted_distances,
            "normalized": normalized,
            "scores": np.ones_like(sorted_distances),
            "selected_mask": selected_mask,
            "extra_text": "random sampling: distance surrogate zeros",
        }
        _save_diagnostics(outdir, "sampling_random", arrays, viz_once=viz_once)

    return selected


def deterministic_leverage_score_sampling(
    full_input_matrix_past: NDArray[np.float64],
    full_output_matrix_past: NDArray[np.float64],
    full_input_matrix_future: NDArray[np.float64],
    full_output_matrix_future: NDArray[np.float64],
    num_columns_to_sample: int,
    *,
    debug: bool = False,
    outdir: Optional[str] = None,
    viz_once: bool = False,
) -> NDArray[np.int_]:
    stacked = _vstack_if_needed(
        full_input_matrix_past,
        full_output_matrix_past,
        full_input_matrix_future,
        full_output_matrix_future,
    )
    num_cols = stacked.shape[1]
    if num_columns_to_sample > num_cols:
        raise ValueError("num_columns_to_sample cannot exceed available columns.")
    _, _, Vt = np.linalg.svd(stacked, full_matrices=False)
    leverage_scores = np.sum(Vt**2, axis=0)
    selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]
    selected_indices = np.sort(selected_indices)

    if debug and outdir is not None:
        sorted_idx = np.argsort(leverage_scores)
        sorted_scores = leverage_scores[sorted_idx]
        if np.all(sorted_scores == 0):
            normalized = np.zeros_like(sorted_scores)
        else:
            normalized = (sorted_scores - np.min(sorted_scores)) / (np.ptp(sorted_scores) + 1e-12)
        pos = np.empty(num_cols, dtype=int)
        pos[sorted_idx] = np.arange(num_cols)
        selected_positions = pos[selected_indices]
        selected_mask = np.zeros(num_cols, dtype=bool)
        selected_mask[selected_positions] = True

        arrays = {
            "distances": None,
            "normalized": normalized,
            "scores": sorted_scores,
            "selected_mask": selected_mask,
            "extra_text": "deterministic leverage scores (sorted by score)",
        }
        _save_diagnostics(outdir, "sampling_leverage", arrays, viz_once=viz_once)

    return selected_indices


def leverage_score_sampling_stochastic(
    input_matrix: NDArray[np.float64],
    output_matrix: NDArray[np.float64],
    num_columns_to_sample: int,
    *,
    debug: bool = False,
    outdir: Optional[str] = None,
    viz_once: bool = False,
) -> NDArray[np.int_]:
    if input_matrix.shape[1] != output_matrix.shape[1]:
        raise ValueError("input and output must have same number of columns")
    if num_columns_to_sample > output_matrix.shape[1]:
        raise ValueError("num_columns_to_sample cannot exceed available columns.")
    _, _, Vt = np.linalg.svd(output_matrix, full_matrices=False)
    leverage_scores = np.sum(Vt**2, axis=0)
    probs = leverage_scores / (np.sum(leverage_scores) + 1e-12)
    selected = np.random.choice(output_matrix.shape[1], size=num_columns_to_sample, replace=False, p=probs)
    selected = np.sort(selected)

    if debug and outdir is not None:
        sorted_idx = np.argsort(leverage_scores)
        sorted_scores = leverage_scores[sorted_idx]
        normalized = (sorted_scores - np.min(sorted_scores)) / (np.ptp(sorted_scores) + 1e-12) if np.ptp(sorted_scores) != 0 else np.zeros_like(sorted_scores)
        pos = np.empty(sorted_scores.size, dtype=int)
        pos[sorted_idx] = np.arange(sorted_scores.size)
        selected_positions = pos[selected]
        selected_mask = np.zeros(sorted_scores.size, dtype=bool)
        selected_mask[selected_positions] = True

        arrays = {
            "distances": None,
            "normalized": normalized,
            "scores": sorted_scores,
            "selected_mask": selected_mask,
            "extra_text": "stochastic leverage (probabilities, sorted)",
        }
        _save_diagnostics(outdir, "sampling_leverage_stochastic", arrays, viz_once=viz_once)

    return selected


def evidence_weights(
    input_matrix_past: NDArray[np.float64],
    output_matrix_past: NDArray[np.float64],
    initial_inputs: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    labels: NDArray[np.int_],
    *,
    neighbours: int = 40,
    ridge: float = 1e-3,
    scale: Any = 0.3,
    prior_log_weights: Optional[NDArray[np.float64]] = None,
    forgetting: float = 0.0,
    floor: float = 0.01,
) -> Tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Evidence of each dataset (label) for the current initial window.

    For every label, the `neighbours` columns closest to the initial window (L2 over past inputs and outputs) are
    combined to fit the window: min ||A g - w||^2 + ridge ||g||^2 s.t. sum(g) = 1 (closed form via the KKT system).
    The RMS residual r_k gives a Gaussian log-likelihood -r_k^2 / (2 scale^2), where `scale` is the residual level of
    matching data (discrepancy principle). scale="auto" uses the best fit of the current window, min_k r_k, as that
    level, so the likelihood depends only on the residual ratios r_k / min_j r_j. With forgetting > 0 the log-posterior accumulates over calls,
    L_t = forgetting * L_{t-1} + loglik_t. Weights are the normalized posterior, mixed with a uniform floor so every
    dataset stays reachable.

    Returns (unique_labels, weights, residuals, log_posterior).
    """
    w = np.concatenate([initial_inputs, initial_outputs])
    H = np.vstack([input_matrix_past, output_matrix_past])
    dist = np.linalg.norm(H - w[:, None], axis=0)
    unique = np.unique(labels)
    residuals = np.empty(len(unique))
    for n, k in enumerate(unique):
        idx = np.flatnonzero(labels == k)
        m = min(neighbours, idx.size)
        near = idx[np.argpartition(dist[idx], m - 1)[:m]] if m < idx.size else idx
        A = H[:, near]
        K = np.block([[A.T @ A + ridge * np.eye(m), np.ones((m, 1))], [np.ones((1, m)), np.zeros((1, 1))]])
        g = np.linalg.solve(K, np.r_[A.T @ w, 1.0])[:m]
        residuals[n] = np.linalg.norm(A @ g - w) / np.sqrt(w.size)
    s_ = max(float(residuals.min()), 1e-9) if str(scale).lower() == "auto" else float(scale)
    loglik = -residuals ** 2 / (2.0 * s_ ** 2)
    log_post = loglik if prior_log_weights is None or prior_log_weights.shape != loglik.shape \
        else forgetting * prior_log_weights + loglik
    log_post = log_post - log_post.max()
    post = np.exp(log_post)
    post /= post.sum()
    weights = (1.0 - floor) * post + floor / len(unique)
    return unique, weights, residuals, log_post


def segment_precompute(
    input_matrix_past: NDArray[np.float64],
    output_matrix_past: NDArray[np.float64],
    num_inputs: int,
    *,
    segment_length: int = 25,
    ridge: float = 0.01,
    stride: int = 1,
) -> Dict[str, Any]:
    """
    Offline part of segment sampling. Segment j holds the `segment_length` consecutive columns starting at j; it is
    kept only if they come from one contiguous recording (each column's past inputs are the next column's shifted by
    one step), so the segment is a Hankel matrix of one trajectory piece. For its past data A_j, the affine ridge fit
    min ||A g - w||^2 + ridge ||g||^2 s.t. sum(g) = 1 has the residual e_j(w) = M_j w + b_j, with M_j = A P A^T - I and
    b_j = A q from the inverse KKT matrix [[P, q], [q^T, s]]. M_j and b_j depend only on the data.
    """
    G = segment_length
    H = np.vstack([input_matrix_past, output_matrix_past])
    U, m = input_matrix_past, num_inputs
    # pair (j, j+1) is contiguous if column j+1 is column j shifted by `stride` samples (the Hankel stride)
    shift = m * stride
    contiguous = np.all(np.isclose(U[shift:, :-1], U[:-shift, 1:], atol=1e-8, rtol=0), axis=0)
    breaks = np.concatenate([[0], np.cumsum(~contiguous)])
    starts = np.arange(H.shape[1] - G + 1)
    starts = starts[breaks[starts + G - 1] == breaks[starts]]  # no break inside the segment

    A = np.lib.stride_tricks.sliding_window_view(H, G, axis=1)[:, starts].transpose(1, 0, 2)  # (S, rows, G)
    K = np.zeros((len(starts), G + 1, G + 1))
    K[:, :G, :G] = A.transpose(0, 2, 1) @ A + ridge * np.eye(G)
    K[:, :G, G] = K[:, G, :G] = 1.0
    K_inv = np.linalg.inv(K)
    P, q = K_inv[:, :G, :G], K_inv[:, :G, G]
    M = A @ P @ A.transpose(0, 2, 1) - np.eye(H.shape[0])
    b = np.einsum("srg,sg->sr", A, q)
    return {"starts": starts, "M": M, "b": b, "segment_length": G, "num_columns": H.shape[1], "breaks": breaks}


def segment_sampling(
    cache: Dict[str, Any],
    initial_inputs: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    num_samples: int,
) -> NDArray[np.int_]:
    """
    Segment sampling: the columns of the recorded segments whose local affine behaviour best explains the initial
    window w (see segment_precompute). Segments are ranked by their residual ||M_j w + b_j||; the best ones are taken
    greedily without overlap, so the QP data is a mosaic Hankel matrix of disjoint trajectory pieces. Segments of a
    single column reduce this to a distance-based (contextual) selection. No labels: conditions only need to be
    constant within one segment.
    """
    w = np.concatenate([initial_inputs, initial_outputs])
    residuals = np.linalg.norm(cache["M"] @ w + cache["b"], axis=1)
    G = cache["segment_length"]
    used = np.zeros(cache["num_columns"], dtype=bool)
    selected = []
    for j in cache["starts"][np.argsort(residuals)]:
        if used[j:j + G].any():
            continue
        used[j:j + G] = True
        selected.append(np.arange(j, j + G))
        if len(selected) * G >= num_samples:
            break
    return np.concatenate(selected)[:num_samples]


def contextual_sampling(
    input_matrix_past: NDArray[np.float64],
    input_matrix_future: NDArray[np.float64],
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_inputs: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    num_samples: int,
    *,
    input_reference: Optional[NDArray[np.float64]] = None,
    output_reference: Optional[NDArray[np.float64]] = None,
    output_weight_matrix: Optional[NDArray[np.float64]] = None,
    input_weight_matrix: Optional[NDArray[np.float64]] = None,
    distance_func: Optional[Callable[..., NDArray[np.float64]]] = None,
    column_weights: Optional[NDArray[np.float64]] = None,
    seed: Optional[int] = 0,
    debug: bool = False,
    outdir: Optional[str] = None,
    viz_once: bool = False,
    temperature: float = 1.0,
    future_weight: float = 1.0,
) -> NDArray[np.int_]:
    """
    Contextual sampling selects the num_samples columns with smallest distances
    computed between (past -> initial) and (future -> reference), using a unified
    distance function by default.

    A custom distance function may be supplied via distance_func which must have
    the same calling signature as the default: (output_matrix_past,
    output_matrix_future, initial_outputs, reference_future, weight_matrix,
    *, debug=False) -> np.ndarray (shape (N,))
    """
    if num_samples > output_matrix_past.shape[1]:
        raise ValueError("num_samples cannot exceed available columns.")

    # Use provided distance function else default stacked distance
    distance_callable = distance_func if distance_func is not None else (
        lambda *a, **k: _euclidean_distance_weighted(*a, future_weight=future_weight, **k))
    dists = distance_callable(
        input_matrix_past,
        input_matrix_future,
        output_matrix_past,
        output_matrix_future,
        initial_inputs,
        initial_outputs,
        input_reference,
        output_reference,
        input_weight_matrix,
        output_weight_matrix,
        debug=debug,
    )

    # temperature (controller.path_sampling.temperature): lower = draw more strictly from the closest columns
    probabilities = np.exp(-(dists - np.min(dists)) / (temperature + 1e-12))
    if column_weights is not None:  # e.g. evidence weight of each column's dataset (evidence_weights)
        probabilities = probabilities * column_weights
    probabilities /= np.sum(probabilities)

    rng = np.random.default_rng(seed)
    
    # choose smallest distances (closest to current / reference)
    #indices = np.argsort(dists)[:num_samples]
    #indices = np.sort(indices)
    indices = rng.choice(dists.shape[0], size=num_samples, replace=False, p=probabilities)

    if debug and outdir is not None:
        distances = dists.copy()
        sorted_idx = np.argsort(distances)
        sorted_distances = distances[sorted_idx]
        if np.all(sorted_distances == 0):
            normalized = np.zeros_like(sorted_distances)
        else:
            normalized = (sorted_distances - np.min(sorted_distances)) / (np.ptp(sorted_distances) + 1e-12)
        scores = 1.0 - normalized

        pos = np.empty(dists.size, dtype=int)
        pos[sorted_idx] = np.arange(dists.size)
        sel_positions = pos[indices]
        selected_mask = np.zeros(dists.size, dtype=bool)
        selected_mask[sel_positions] = True

        arrays = {
            "distances": sorted_distances,
            "normalized": normalized,
            "scores": scores,
            "selected_mask": selected_mask,
            "extra_text": "contextual: unified stacked distances (sorted)",
        }
        _save_diagnostics(outdir, "sampling_contextual", arrays, viz_once=viz_once)

    #fig, ax = plt.subplots()
    #plot_selection(ax, output_matrix_past, output_matrix_future, indices, initial_outputs=initial_outputs, reference_outputs=output_reference, title="Selection")
    #plt.show()

    return indices


def path_distance_sampling(
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    reference_future: NDArray[np.float64],
    num_samples: int,
    *,
    weight_matrix: Optional[NDArray[np.float64]] = None,
    spread_func: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
    percentile_scale: float = 50.0,
    clip_percentiles: Optional[Tuple[float, float]] = None,
    debug: bool = False,
    outdir: Optional[str] = None,
    viz_once: bool = False,
    seed: Optional[int] = None,
    distance_func: Optional[Callable[..., NDArray[np.float64]]] = None,
) -> NDArray[np.int_]:
    """
    Path-distance sampling - always stochastic (probabilities proportional to spread scores).
    Accepts optional seed which, if provided, is used to create a local RNG for reproducible sampling.

    The distance computation may be customized by passing distance_func with the
    same signature as the default one; otherwise the built-in stacked-distance
    (same as contextual_sampling's default) is used.
    """
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    if N != N2:
        raise ValueError("Mismatched column count between past and future")
    if num_samples > N:
        raise ValueError("num_samples cannot exceed available columns.")
    if initial_outputs.ndim != 1:
        raise ValueError("initial_outputs must be 1D")
    if reference_future.ndim != 1:
        raise ValueError("reference_future must be 1D")

    # Use provided distance function else default stacked distance
    distance_callable = distance_func if distance_func is not None else _default_stacked_distance
    dists = distance_callable(
        output_matrix_past,
        output_matrix_future,
        initial_outputs,
        reference_future,
        weight_matrix,
        debug=debug,
    )
    dists = dists - min(dists) # Adjusting such that the lowest point is equal to 0
    if debug:
        print("path_distance_sampling: raw dists:", dists)

    if clip_percentiles is not None:
        low_pct, high_pct = clip_percentiles
        if not (0 <= low_pct <= 100 and 0 <= high_pct <= 100 and low_pct <= high_pct):
            raise ValueError("clip_percentiles must be (low_pct, high_pct) with 0<=low<=high<=100")
        low_val = np.percentile(dists, low_pct)
        high_val = np.percentile(dists, high_pct)
        dists_clipped = np.clip(dists, low_val, high_val)
        if debug:
            print(f"path_distance_sampling: clipped dists to percentiles {low_pct},{high_pct} -> [{low_val},{high_val}]")
    else:
        dists_clipped = dists

    if not (0 <= percentile_scale <= 100):
        raise ValueError("percentile_scale must be between 0 and 100")
    scale = np.percentile(dists_clipped, percentile_scale)
    if scale == 0:
        mean_abs = float(np.mean(np.abs(dists_clipped)))
        scale = mean_abs if mean_abs > 0 else 1.0

    normalized = dists_clipped / (scale + 1e-12)

    if debug:
        print(f"path_distance_sampling: scale (pct {percentile_scale}) = {scale}")
        print("path_distance_sampling: normalized dists:", normalized)

    if spread_func is None:
        def _default_spread(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.exp(-0.5 * (x ** 2))
        spread_func = _default_spread

    scores = spread_func(normalized)
    scores = np.asarray(scores, dtype=np.float64)
    scores = np.clip(scores, 0.0, None)

    if debug:
        print("path_distance_sampling: scores:", scores)

    # Use a local RNG seeded from config if provided to keep sampling reproducible
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    eps = 1e-12
    if np.all(scores == 0):
        # fallback: inverse-distance probabilities (smaller distances -> larger prob)
        inv = 1.0 / (dists_clipped + eps)
        probs = inv / (np.sum(inv) + eps)
        if debug:
            print("path_distance_sampling: all scores zero, using inverse-distance probabilities for sampling")
    else:
        probs = scores / (np.sum(scores) + eps)
        probs = np.clip(probs, 0.0, None)
        s = np.sum(probs)
        if s <= 0:
            probs = np.ones_like(probs) / float(len(probs))
        else:
            probs = probs / float(np.sum(probs))

    # draw without replacement using the local RNG
    chosen = rng.choice(np.arange(N), size=num_samples, replace=False, p=probs)
    chosen = np.sort(chosen)

    # Debug visualization (unchanged)
    if debug and outdir is not None:
        sorted_idx = np.argsort(dists_clipped)
        sorted_distances = dists_clipped[sorted_idx]
        sorted_normalized = normalized[sorted_idx]
        sorted_scores = scores[sorted_idx]

        pos = np.empty(N, dtype=int)
        pos[sorted_idx] = np.arange(N)
        sel_positions = pos[chosen]
        selected_mask = np.zeros(N, dtype=bool)
        selected_mask[sel_positions] = True

        arrays = {
            "distances": sorted_distances,
            "normalized": sorted_normalized,
            "scores": sorted_scores,
            "selected_mask": selected_mask,
            "extra_text": f"percentile_scale={percentile_scale}, clip={clip_percentiles}, scale={scale:.6g}, seed={seed}",
        }
        _save_diagnostics(outdir, "sampling_path", arrays, viz_once=viz_once)

    return chosen


__all__ = [
    "random_sampling",
    "deterministic_leverage_score_sampling",
    "leverage_score_sampling_stochastic",
    "contextual_sampling",
    "path_distance_sampling",
]