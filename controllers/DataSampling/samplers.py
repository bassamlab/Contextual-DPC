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
- The bottom subplot now shows cumulative percentage chosen (and percentage
  not chosen) computed as a cumulative count relative to the total number of
  trajectories (so the series is non-decreasing).
- Additionally a second pair of figures is produced that has the same content
  but uses distance as the x-axis instead of integer rank (so you can see the
  spread as a function of distance).
- Only PNGs are produced (no CSV/NPZ) to reduce IO overhead.
"""
from typing import Optional, Callable, Tuple
import os
from pathlib import Path
import re

import numpy as np
from numpy.typing import NDArray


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


def _save_plots(out_base: Path, arrays: dict, prefix: str, zoom_n: Optional[int] = None) -> None:
    """
    Save two PNGs: global and zoomed view.

    Top subplot: distance (or normalized) vs rank; overlay normalized spread score (0..1).
    Bottom subplot: cumulative percentage chosen (relative to TOTAL trajectories) vs rank.

    Also produces two additional PNGs with the same content but plotted vs distance
    (x axis = distance) instead of integer rank: '{base}.by_distance.png' and
    '{base}.by_distance.zoom.png'.

    The spread score normalization uses the same global min/max so the zoom and
    global view are consistent.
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
        # nothing to plot
        return

    # scores may be present separately (spread function output)
    scores = np.asarray(arrays.get("scores"), dtype=float) if arrays.get("scores") is not None else None
    sel_mask = np.asarray(arrays.get("selected_mask"), dtype=bool) if arrays.get("selected_mask") is not None else np.zeros(y.size, dtype=bool)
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
            # constant scores -> clamp into [0,1]
            sc_norm_full = np.clip(sc, 0.0, 1.0)
    else:
        sc_norm_full = None

    # Compute cumulative percentage chosen relative to TOTAL # trajectories:
    # pct_chosen_cumulative[i] = (number of selected up to rank i) / N * 100
    cum_selected = np.cumsum(sel_mask.astype(int))
    pct_chosen_cumulative = (cum_selected / float(N)) * 100.0
    pct_not_chosen_cumulative = 100.0 - pct_chosen_cumulative

    # --- GLOBAL FIGURE (vs rank) ---
    try:
        fig, (ax_top, ax_bot) = plt.subplots(nrows=2, ncols=1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})

        # Top: main curve (distance/normalized/score) vs rank
        ax_top.plot(ranks, y, linestyle="-", marker=".", markersize=4, alpha=0.9, label=y_label)
        if sel_mask.any():
            ax_top.scatter(ranks[sel_mask], y[sel_mask], color="red", s=50, marker="*", label="selected")
        ax_top.set_xlabel("rank (sorted by distance)")
        ax_top.set_ylabel(y_label)
        ax_top.set_title(f"{prefix} — distance & spread (global, vs rank)")
        ax_top.grid(True)

        # Overlay normalized spread score (global normalization)
        if sc_norm_full is not None:
            ax2 = ax_top.twinx()
            ax2.plot(ranks, sc_norm_full, linestyle="--", color="tab:green", alpha=0.9, label="spread score (norm)")
            ax2.set_ylabel("spread score (normalized 0..1)")
            # combined legend
            lines, labels = ax_top.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax_top.legend(lines + lines2, labels + labels2, loc="best", fontsize="small")
        else:
            ax_top.legend(loc="best", fontsize="small")

        if extra_text:
            ax_top.text(0.01, 0.98, str(extra_text), transform=ax_top.transAxes, va="top", ha="left", fontsize=8)

        # Bottom: cumulative percentage chosen (relative to TOTAL) vs rank
        ax_bot.plot(ranks, pct_chosen_cumulative, color="tab:red", label="% chosen (cumulative of total)")
        ax_bot.plot(ranks, pct_not_chosen_cumulative, color="tab:gray", label="% not chosen (100 - chosen)")
        ax_bot.set_xlabel("rank (sorted by distance)")
        ax_bot.set_ylabel("percentage [%]")
        ax_bot.set_title("Cumulative percentage chosen vs rank (relative to total trajectories)")
        ax_bot.set_ylim(0, 100)
        ax_bot.grid(True, axis="y")
        ax_bot.legend(loc="best", fontsize="small")

        fig.tight_layout()
        fig.savefig(str(out_base.with_suffix(".png")), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: failed to save global diagnostic plot {out_base.with_suffix('.png')}: {e}")

    # --- ZOOM FIGURE (first zoom_n ranks, vs rank) ---
    if zoom_n is None:
        zoom_n = min(max(20, int(0.1 * N)), 200, N)
    zoom_n = min(max(1, int(zoom_n)), N)

    try:
        zoom_y = y[:zoom_n]
        zoom_ranks = np.arange(zoom_n)
        zoom_sel_mask = sel_mask[:zoom_n]
        zoom_sc_norm = sc_norm_full[:zoom_n] if sc_norm_full is not None else None

        # recompute cumulative percentage chosen for zoom window but still relative to TOTAL
        zcum_selected = np.cumsum(zoom_sel_mask.astype(int))
        zpct_chosen_cumulative = (zcum_selected / float(N)) * 100.0
        zpct_not_chosen_cumulative = 100.0 - zpct_chosen_cumulative

        figz, (az_top, az_bot) = plt.subplots(nrows=2, ncols=1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})
        az_top.plot(zoom_ranks, zoom_y, linestyle="-", marker=".", markersize=4, alpha=0.9, label=y_label)
        if zoom_sel_mask.any():
            az_top.scatter(zoom_ranks[zoom_sel_mask], zoom_y[zoom_sel_mask], color="red", s=50, marker="*", label="selected")
        az_top.set_xlabel("rank (sorted by distance)")
        az_top.set_ylabel(y_label)
        az_top.set_title(f"{prefix} — distance & spread (zoom, vs rank 0..{zoom_n - 1})")
        az_top.grid(True)

        if zoom_sc_norm is not None:
            az2 = az_top.twinx()
            az2.plot(zoom_ranks, zoom_sc_norm, linestyle="--", color="tab:green", alpha=0.9, label="spread score (norm, global)")
            az2.set_ylabel("spread score (normalized 0..1)")
            lines, labels = az_top.get_legend_handles_labels()
            lines2, labels2 = az2.get_legend_handles_labels()
            az_top.legend(lines + lines2, labels + labels2, loc="best", fontsize="small")
        else:
            az_top.legend(loc="best", fontsize="small")

        if extra_text:
            az_top.text(0.01, 0.98, str(extra_text), transform=az_top.transAxes, va="top", ha="left", fontsize=8)

        az_bot.plot(zoom_ranks, zpct_chosen_cumulative, color="tab:red", label="% chosen (cumulative of total)")
        az_bot.plot(zoom_ranks, zpct_not_chosen_cumulative, color="tab:gray", label="% not chosen (100 - chosen)")
        az_bot.set_xlabel("rank (sorted by distance)")
        az_bot.set_ylabel("percentage [%]")
        az_bot.set_ylim(0, 100)
        az_bot.grid(True, axis="y")
        az_bot.legend(loc="best", fontsize="small")

        figz.tight_layout()
        figz.savefig(str(out_base.with_suffix(".zoom.png")), dpi=150)
        plt.close(figz)
    except Exception as e:
        print(f"Warning: failed to save zoom diagnostic plot {out_base.with_suffix('.zoom.png')}: {e}")

    # --- ADDITIONAL FIGURES: same content but plotted vs distance (x-axis = distance) ---
    # Choose x_by_distance: prefer explicit distances array, otherwise use y values.
    x_by_distance = None
    if arrays.get("distances") is not None:
        x_by_distance = np.asarray(arrays["distances"], dtype=float)
    else:
        # fallback: use y as x (it may be normalized or score)
        x_by_distance = y.copy()

    # We will plot cumulative chosen vs x_by_distance (x is monotonic because arrays are expected sorted by distance)
    try:
        fig2, (ax2_top, ax2_bot) = plt.subplots(nrows=2, ncols=1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})

        # Top: main curve vs distance
        ax2_top.plot(x_by_distance, y, linestyle="-", marker=".", markersize=4, alpha=0.9, label=y_label)
        if sel_mask.any():
            ax2_top.scatter(x_by_distance[sel_mask], y[sel_mask], color="red", s=50, marker="*", label="selected")
        ax2_top.set_xlabel("distance (sorted)")
        ax2_top.set_ylabel(y_label)
        ax2_top.set_title(f"{prefix} — distance & spread (global, vs distance)")
        ax2_top.grid(True)

        # Overlay spread score normalized as function of distance (global normalization)
        if sc_norm_full is not None:
            ax2b = ax2_top.twinx()
            ax2b.plot(x_by_distance, sc_norm_full, linestyle="--", color="tab:green", alpha=0.9, label="spread score (norm)")
            ax2b.set_ylabel("spread score (normalized 0..1)")
            lines, labels = ax2_top.get_legend_handles_labels()
            lines2, labels2 = ax2b.get_legend_handles_labels()
            ax2_top.legend(lines + lines2, labels + labels2, loc="best", fontsize="small")
        else:
            ax2_top.legend(loc="best", fontsize="small")

        if extra_text:
            ax2_top.text(0.01, 0.98, str(extra_text), transform=ax2_top.transAxes, va="top", ha="left", fontsize=8)

        # Bottom: cumulative percentage chosen (relative to total) vs distance
        ax2_bot.plot(x_by_distance, pct_chosen_cumulative, color="tab:red", label="% chosen (cumulative of total)")
        ax2_bot.plot(x_by_distance, pct_not_chosen_cumulative, color="tab:gray", label="% not chosen (100 - chosen)")
        ax2_bot.set_xlabel("distance (sorted)")
        ax2_bot.set_ylabel("percentage [%]")
        ax2_bot.set_title("Cumulative percentage chosen vs distance")
        ax2_bot.set_ylim(0, 100)
        ax2_bot.grid(True, axis="y")
        ax2_bot.legend(loc="best", fontsize="small")

        fig2.tight_layout()
        fig2.savefig(str(out_base.with_suffix(".by_distance.png")), dpi=150)
        plt.close(fig2)
    except Exception as e:
        print(f"Warning: failed to save global by-distance plot {out_base.with_suffix('.by_distance.png')}: {e}")

    # Zoomed by-distance figure (first zoom_n ranks but plotted vs distance)
    try:
        zx = x_by_distance[:zoom_n]
        zy = y[:zoom_n]
        zsel = sel_mask[:zoom_n]
        zsc = sc_norm_full[:zoom_n] if sc_norm_full is not None else None
        zpct_chosen_cumulative = pct_chosen_cumulative[:zoom_n]
        zpct_not_chosen_cumulative = pct_not_chosen_cumulative[:zoom_n]

        fig3, (az2_top, az2_bot) = plt.subplots(nrows=2, ncols=1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})
        az2_top.plot(zx, zy, linestyle="-", marker=".", markersize=4, alpha=0.9, label=y_label)
        if zsel.any():
            az2_top.scatter(zx[zsel], zy[zsel], color="red", s=50, marker="*", label="selected")
        az2_top.set_xlabel("distance (sorted)")
        az2_top.set_ylabel(y_label)
        az2_top.set_title(f"{prefix} — distance & spread (zoom, vs distance)")
        az2_top.grid(True)

        if zsc is not None:
            az2b = az2_top.twinx()
            az2b.plot(zx, zsc, linestyle="--", color="tab:green", alpha=0.9, label="spread score (norm, global)")
            az2b.set_ylabel("spread score (normalized 0..1)")
            lines, labels = az2_top.get_legend_handles_labels()
            lines2, labels2 = az2b.get_legend_handles_labels()
            az2_top.legend(lines + lines2, labels + labels2, loc="best", fontsize="small")
        else:
            az2_top.legend(loc="best", fontsize="small")

        if extra_text:
            az2_top.text(0.01, 0.98, str(extra_text), transform=az2_top.transAxes, va="top", ha="left", fontsize=8)

        az2_bot.plot(zx, zpct_chosen_cumulative, color="tab:red", label="% chosen (cumulative of total)")
        az2_bot.plot(zx, zpct_not_chosen_cumulative, color="tab:gray", label="% not chosen (100 - chosen)")
        az2_bot.set_xlabel("distance (sorted)")
        az2_bot.set_ylabel("percentage [%]")
        az2_bot.set_ylim(0, 100)
        az2_bot.grid(True, axis="y")
        az2_bot.legend(loc="best", fontsize="small")

        fig3.tight_layout()
        fig3.savefig(str(out_base.with_suffix(".by_distance.zoom.png")), dpi=150)
        plt.close(fig3)
    except Exception as e:
        print(f"Warning: failed to save zoom by-distance plot {out_base.with_suffix('.by_distance.zoom.png')}: {e}")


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
    try:
        _save_plots(base, arrays, prefix)
    except Exception as e:
        print(f"Warning: failed to save plots for {base}: {e}")

    # create sentinel if requested
    try:
        if viz_once:
            sentinel.touch(exist_ok=True)
    except Exception:
        # non-fatal if we cannot create sentinel
        pass


# ---------- sampler implementations (unchanged behaviour) ----------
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
    selected = np.random.choice(num_cols, size=num_columns_to_sample, replace=False)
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


def contextual_sampling(
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    reference_future: NDArray[np.float64],
    num_samples: int,
    *,
    weight_matrix: Optional[NDArray[np.float64]] = None,
    debug: bool = False,
    outdir: Optional[str] = None,
    viz_once: bool = False,
) -> NDArray[np.int_]:
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    if N != N2:
        raise ValueError("Mismatched column count between past and future")
    if initial_outputs.ndim != 1:
        raise ValueError("initial_outputs must be 1D")
    if reference_future.ndim != 1:
        raise ValueError("reference_future must be 1D")

    diffs_p = output_matrix_past - initial_outputs[:, None]
    dists_p = np.linalg.norm(diffs_p, axis=0)

    if weight_matrix is None:
        weights = np.ones(Df)
    else:
        if weight_matrix.ndim == 1:
            channel_weights = weight_matrix
        else:
            channel_weights = np.diag(weight_matrix)
        Tp = reference_future.shape[0] // channel_weights.shape[0]
        weights = np.tile(channel_weights, Tp)

    diffs_f = (output_matrix_future - reference_future[:, None]) * weights[:, None]
    dists_f = np.linalg.norm(diffs_f, axis=0)

    dists_p_norm = (dists_p - np.mean(dists_p)) / (np.std(dists_p) + 1e-12)
    dists_f_norm = (dists_f - np.mean(dists_f)) / (np.std(dists_f) + 1e-12)
    combined = dists_p_norm + dists_f_norm

    indices = np.argsort(combined)[:num_samples]
    indices = np.sort(indices)

    if debug and outdir is not None:
        distances = combined.copy()
        sorted_idx = np.argsort(distances)
        sorted_distances = distances[sorted_idx]
        if np.all(sorted_distances == 0):
            normalized = np.zeros_like(sorted_distances)
        else:
            normalized = (sorted_distances - np.min(sorted_distances)) / (np.ptp(sorted_distances) + 1e-12)
        scores = 1.0 - normalized

        pos = np.empty(N, dtype=int)
        pos[sorted_idx] = np.arange(N)
        sel_positions = pos[indices]
        selected_mask = np.zeros(N, dtype=bool)
        selected_mask[sel_positions] = True

        arrays = {
            "distances": sorted_distances,
            "normalized": normalized,
            "scores": scores,
            "selected_mask": selected_mask,
            "extra_text": "contextual: combined (past+future) distances (sorted)",
        }
        _save_diagnostics(outdir, "sampling_contextual", arrays, viz_once=viz_once)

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
) -> NDArray[np.int_]:
    """
    Path-distance sampling: ALWAYS performs stochastic sampling proportional
    to the spread-function scores. If all scores are zero, falls back to
    inverse-distance probabilities.

    Note: deterministic/top-k behaviour was removed per request; choose a
    different sampler if deterministic selection is desired.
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

    # compute past and future diffs
    diffs_p = output_matrix_past - initial_outputs[:, None]

    # handle weight_matrix semantics (same as before)
    if weight_matrix is None:
        weights = np.ones(Df)
    else:
        if weight_matrix.ndim == 1:
            channel_weights = weight_matrix
            Tp = reference_future.shape[0] // channel_weights.shape[0] if channel_weights.shape[0] != 0 else 1
            weights = np.tile(channel_weights, Tp)
        elif weight_matrix.ndim == 2 and weight_matrix.shape[0] == weight_matrix.shape[1]:
            channel_weights = np.diag(weight_matrix)
            Tp = reference_future.shape[0] // channel_weights.shape[0] if channel_weights.shape[0] != 0 else 1
            weights = np.tile(channel_weights, Tp)
        elif weight_matrix.ndim == 1 and weight_matrix.shape[0] == Df:
            weights = weight_matrix
        else:
            raise ValueError("weight_matrix must be 1D channel vector, a square diagonal matrix, or a per-row 1D vector of length Df")

    diffs_f = (output_matrix_future - reference_future[:, None]) * weights[:, None]

    stacked_diffs = np.vstack([diffs_p, diffs_f])  # shape (Dp+Df, N)
    dists = np.linalg.norm(stacked_diffs, axis=0)  # (N,)

    if debug:
        print("path_distance_sampling: raw dists:", dists)

    # clipping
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

    # scaling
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

    # spread function
    if spread_func is None:
        def _default_spread(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.exp(-0.5 * (x ** 2))
        spread_func = _default_spread

    scores = spread_func(normalized)
    scores = np.asarray(scores, dtype=np.float64)
    scores = np.clip(scores, 0.0, None)

    if debug:
        print("path_distance_sampling: scores:", scores)

    # always stochastic: probabilities proportional to scores; fallback to inverse-distance probs
    eps = 1e-12
    if np.all(scores == 0):
        # fallback: inverse-distance probabilities (larger prob for smaller distance)
        inv = 1.0 / (dists_clipped + eps)
        probs = inv / (np.sum(inv) + eps)
        if debug:
            print("path_distance_sampling: all scores zero, using inverse-distance probabilities for sampling")
    else:
        probs = scores / (np.sum(scores) + eps)
        # numeric safety
        probs = np.clip(probs, 0.0, None)
        s = np.sum(probs)
        if s <= 0:
            probs = np.ones_like(probs) / float(len(probs))
        else:
            probs = probs / float(np.sum(probs))

    # sample without replacement according to probs
    chosen = np.random.choice(N, size=num_samples, replace=False, p=probs,)
    chosen = np.sort(chosen)

    # debug visualization (unchanged structure)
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
            "extra_text": f"percentile_scale={percentile_scale}, clip={clip_percentiles}, scale={scale:.6g}",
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