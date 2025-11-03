"""
Sampling routines returning selected column indices (np.ndarray of ints).
This file implements the samplers; path_distance_sampling accepts an arbitrary
spread_func (callable) so callers (selection) can resolve the distribution via cfg.

Visualization and diagnostics:
- Each sampler accepts debug: bool and outdir: Optional[str]. When debug and outdir
  are provided, the sampler saves two numbered PNG diagnostics into a dedicated
  subdirectory: outdir / "visualizations".
- Visualizations focus on distances (when available) and show which distances were
  selected. The plotted data are sorted by distance (rank) so plots show the spread
  shape independent of original indices.
- Two PNGs are saved per invocation: a global view and a zoomed-in view (first
  portion of sorted ranks) to show the shape.
- CSV / NPZ saving was removed to avoid IO overhead and speed up computation.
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
    """
    Return a base path (without extension) like {prefix}_{NNNN} inside outdir;
    ensures we don't overwrite existing files by scanning existing names.
    """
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
    Save two PNGs: global and zoomed view. Arrays expected:
      - 'distances' (preferred) or 'normalized' or 'scores'
      - 'selected_mask' boolean mask aligned with sorted rank
      - 'extra_text' optional metadata

    No CSV/NPZ are written (user requested faster execution and IDE-friendly visuals).
    """
    try:
        import matplotlib.pyplot as plt  # lazy import so matplotlib is optional
    except Exception:
        plt = None

    if plt is None:
        # no plotting library available; skip plotting silently (or print warning)
        print("Warning: matplotlib not available; skipping diagnostic plots.")
        return

    # Determine x and y for plotting (prefer distances, then normalized, then scores)
    y = None
    label = None
    if arrays.get("distances") is not None:
        y = np.asarray(arrays["distances"], dtype=float)
        label = "distance"
    elif arrays.get("normalized") is not None:
        y = np.asarray(arrays["normalized"], dtype=float)
        label = "normalized_distance"
    elif arrays.get("scores") is not None:
        y = np.asarray(arrays["scores"], dtype=float)
        label = "score"
    else:
        # nothing to plot
        return

    N = y.size
    x = np.arange(N)
    sel_mask = arrays.get("selected_mask")
    if sel_mask is None:
        sel_mask = np.zeros(N, dtype=bool)
    else:
        sel_mask = np.asarray(sel_mask, dtype=bool)

    extra_text = arrays.get("extra_text", "")

    # Global plot
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, y, linestyle="-", marker=".", markersize=4, alpha=0.9, label=label)
        if sel_mask.any():
            ax.scatter(x[sel_mask], y[sel_mask], color="red", s=60, marker="*", label="selected")
        ax.set_xlabel("rank (sorted by distance)")
        ax.set_ylabel(label)
        ax.set_title(f"{prefix} (global)")
        ax.grid(True)
        if extra_text:
            ax.text(0.01, 0.99, str(extra_text), transform=ax.transAxes, va="top", ha="left", fontsize=8)
        ax.legend(loc="best", fontsize="small")
        fig.tight_layout()
        fig.savefig(str(out_base.with_suffix(".png")), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: failed to save global plot {out_base.with_suffix('.png')}: {e}")

    # Zoomed plot: choose zoom window around smallest distances / first zoom_n ranks
    if zoom_n is None:
        # choose 10% or up to 200 points, at least 20 if available
        zoom_n = min(max(20, int(0.1 * N)), 200, N)

    if zoom_n <= 0:
        return

    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x[:zoom_n], y[:zoom_n], linestyle="-", marker=".", markersize=4, alpha=0.9, label=label)
        if sel_mask.any():
            sel_in_zoom = sel_mask[:zoom_n]
            if sel_in_zoom.any():
                ax.scatter(x[:zoom_n][sel_in_zoom], y[:zoom_n][sel_in_zoom], color="red", s=60, marker="*", label="selected")
        ax.set_xlabel("rank (sorted by distance)")
        ax.set_ylabel(label)
        ax.set_title(f"{prefix} (zoom 0..{zoom_n - 1})")
        ax.grid(True)
        if extra_text:
            ax.text(0.01, 0.99, str(extra_text), transform=ax.transAxes, va="top", ha="left", fontsize=8)
        ax.legend(loc="best", fontsize="small")
        fig.tight_layout()
        fig.savefig(str(out_base.with_suffix(".zoom.png")), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: failed to save zoom plot {out_base.with_suffix('.zoom.png')}: {e}")


def _save_diagnostics(outdir: Optional[str], prefix: str, arrays: dict) -> None:
    """
    Save diagnostics into outdir/visualizations with a base name prefix_{NNNN}.
    Writes only PNGs (global + zoom) to reduce IO cost and simplify analysis.
    """
    if outdir is None:
        return
    outdir_p = Path(outdir)
    viz_dir = outdir_p / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)
    base = _next_numbered_base(viz_dir, prefix, width=4)

    # Save plots (global + zoom)
    try:
        _save_plots(base, arrays, prefix)
    except Exception as e:
        print(f"Warning: failed to save plots for {base}: {e}")


def random_sampling(
    full_input_matrix_past: NDArray[np.float64],
    full_output_matrix_past: NDArray[np.float64],
    full_input_matrix_future: NDArray[np.float64],
    full_output_matrix_future: NDArray[np.float64],
    num_columns_to_sample: int,
    *,
    debug: bool = False,
    outdir: Optional[str] = None,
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
        # treat 'distances' as zeros for random sampling (distance-surrogate)
        distances = np.zeros(num_cols, dtype=float)
        sorted_idx = np.argsort(distances)
        sorted_distances = distances[sorted_idx]
        normalized = sorted_distances.copy()
        # map selected original indices to positions in sorted order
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
        _save_diagnostics(outdir, "sampling_random", arrays)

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
        # leverage doesn't define a "distance from path"; sort by score to visualize spread of leverage
        sorted_idx = np.argsort(leverage_scores)
        sorted_scores = leverage_scores[sorted_idx]
        if np.all(sorted_scores == 0):
            normalized = np.zeros_like(sorted_scores)
        else:
            normalized = (sorted_scores - np.min(sorted_scores)) / (np.ptp(sorted_scores) + 1e-12)
        # selected positions in sorted ordering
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
        _save_diagnostics(outdir, "sampling_leverage", arrays)

    return selected_indices


def leverage_score_sampling_stochastic(
    input_matrix: NDArray[np.float64],
    output_matrix: NDArray[np.float64],
    num_columns_to_sample: int,
    *,
    debug: bool = False,
    outdir: Optional[str] = None,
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
        _save_diagnostics(outdir, "sampling_leverage_stochastic", arrays)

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
        # treat 'combined' as a distance and sort by it
        distances = combined.copy()
        sorted_idx = np.argsort(distances)
        sorted_distances = distances[sorted_idx]
        if np.all(sorted_distances == 0):
            normalized = np.zeros_like(sorted_distances)
        else:
            normalized = (sorted_distances - np.min(sorted_distances)) / (np.ptp(sorted_distances) + 1e-12)
        scores = 1.0 - normalized  # higher means more preferred in plotting convention

        # map selected indices to positions in sorted array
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
        _save_diagnostics(outdir, "sampling_contextual", arrays)

    return indices


def path_distance_sampling(
    output_matrix_past: NDArray[np.float64],
    output_matrix_future: NDArray[np.float64],
    initial_outputs: NDArray[np.float64],
    reference_future: NDArray[np.float64],
    num_samples: int,
    *,
    weight_matrix: Optional[NDArray[np.float64]] = None,
    # spread_func maps normalized distances -> score (higher is better). If None a Gaussian-like decay is used.
    spread_func: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
    # percentile used to scale distances before applying spread_func (e.g. 50 -> median scaling).
    percentile_scale: float = 50.0,
    # optional clip percentiles (low_pct, high_pct) applied to raw distances before scaling (both in [0,100]).
    clip_percentiles: Optional[Tuple[float, float]] = None,
    # If True, perform probabilistic sampling proportional to scores instead of top-k deterministic.
    stochastic: bool = False,
    debug: bool = False,
    outdir: Optional[str] = None,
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

    stacked_diffs = np.vstack([diffs_p, diffs_f])  # shape (Dp+Df, N)
    dists = np.linalg.norm(stacked_diffs, axis=0)  # (N,)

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

    chosen: Optional[NDArray[np.int_]] = None

    if np.all(scores == 0):
        inv = 1.0 / (dists_clipped + 1e-12)
        probs = inv / np.sum(inv)
        if debug:
            print("path_distance_sampling: all scores zero, falling back to inverse-distance probs")
        if stochastic:
            chosen = np.random.choice(N, size=num_samples, replace=False, p=probs)
            chosen = np.sort(chosen)
        else:
            # choose smallest distances deterministically
            chosen = np.argsort(dists_clipped)[:num_samples]
            chosen = np.sort(chosen)
    else:
        if stochastic:
            probs = scores / (np.sum(scores) + 1e-12)
            chosen = np.random.choice(N, size=num_samples, replace=False, p=probs)
            chosen = np.sort(chosen)
        else:
            selected = np.argsort(scores)[-num_samples:]
            chosen = np.sort(selected)

    if debug and outdir is not None:
        # Sort by raw (clipped) distances and visualize the spread shape vs rank
        sorted_idx = np.argsort(dists_clipped)
        sorted_distances = dists_clipped[sorted_idx]
        sorted_normalized = normalized[sorted_idx]
        sorted_scores = scores[sorted_idx]

        # map chosen original indices to positions in sorted ordering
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
            "extra_text": f"percentile_scale={percentile_scale}, clip={clip_percentiles}, stochastic={stochastic}, scale={scale:.6g}",
        }
        _save_diagnostics(outdir, "sampling_path", arrays)

    return chosen


__all__ = [
    "random_sampling",
    "deterministic_leverage_score_sampling",
    "leverage_score_sampling_stochastic",
    "contextual_sampling",
    "path_distance_sampling",
]