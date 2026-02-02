"""
Filtering submodule core orchestrator (new version).

This file replaces the previous single-file implementation with a focused,
config-driven orchestrator that:

- Reads tuning options from `filter_settings` and `preprocess_options`.
- Supports an explicit `ratio_bins_per` override to make hashing finer.
- Runs the rehash pass (two thresholds), prints pre/post sizes, and records
  rehash debug info in meta.
- Merges very small buckets (size < merge_small_buckets_below) into nearest
  larger buckets (hash-space L1) to avoid many tiny buckets.
- Skips filtering trajectories belonging to buckets that did not meaningfully
  shrink after rehash (configurable thresholds) to save compute.
- Uses shared memory + ProcessPoolExecutor for parallel distance computations
  when available.
- Returns (input_matrix[:, keep], output_matrix[:, keep], meta) as before.

Drop this file at data_processing/filtering/core.py
"""
import time
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from tqdm.auto import tqdm

from .stats import trajectory_hash_batch, hash_debug_info
from .sampling import sample_pairs_hash_aware, sample_distance_bounds
from .rehash import (
    rehash_large_buckets_using_extra_feature,
    merge_small_buckets,
)
from .workers import _worker_init, process_bucket_worker

try:
    from multiprocessing import shared_memory as mp_shared_memory
except Exception:
    mp_shared_memory = None


def filter_similar_paths(
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    init_horizon: int,
    pred_horizon: int,
    filter_settings: Optional[dict] = None,
    preprocess_options: Optional[dict] = None,
    verbose: bool = False,
    orig_output_matrix: Optional[np.ndarray] = None,
    num_outputs: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Orchestrator: apply hash -> optional rehash -> optional merge small buckets ->
    sample distances -> filter buckets in parallel. Returns filtered matrices + meta.

    Important config keys (in filter_settings or preprocess_options):
      - distance_function: name for distance selector
      - target_avg_bucket_size: int
      - ratio_bins_per: override int (makes hashing finer)
      - enable_rehash: bool
      - rehash_threshold, rehash_threshold_second, rehash_bins
      - merge_small_buckets_below: int (default 5)
      - rehash_skip_shrink_abs, rehash_skip_shrink_ratio, rehash_skip_unchanged
      - debug_buckets, debug_hashing, debug_rehash
      - num_workers, show_progress, seed
    """
    if filter_settings is None:
        filter_settings = {}
    if preprocess_options is None:
        preprocess_options = {}

    # ---------- parse settings ----------
    distance_function = filter_settings.get("distance_function", "dtw")
    min_relative_distance = float(filter_settings.get("min_relative_distance", 0.1))
    max_relative_similarity = float(filter_settings.get("max_relative_similarity", 0.95))
    distance_sample_size = int(filter_settings.get("max_number_distance_samples", 500))
    max_sample_buckets = int(filter_settings.get("max_sample_buckets", 100))

    show_progress = bool(preprocess_options.get("show_progress", False))
    debug_buckets = bool(preprocess_options.get("debug_buckets", False))
    debug_hashing = bool(preprocess_options.get("debug_hashing", False))
    debug_rehash = bool(preprocess_options.get("debug_rehash", False))
    seed = preprocess_options.get("seed", filter_settings.get("seed", None))
    num_workers = int(preprocess_options.get("num_workers", 12))
    target_avg_bucket_size = preprocess_options.get("target_avg_bucket_size", None)

    # hashing override (explicit)
    ratio_bins_per_override = preprocess_options.get("ratio_bins_per", filter_settings.get("ratio_bins_per", None))

    # rehash config
    rehash_enabled = bool(preprocess_options.get("enable_rehash", True))
    rehash_threshold = int(preprocess_options.get("rehash_threshold", 50))
    rehash_threshold_second = int(preprocess_options.get("rehash_threshold_second", 50))
    rehash_bins = int(preprocess_options.get("rehash_bins", 4))

    # merging (small buckets)
    min_merge_size = int(preprocess_options.get("merge_small_buckets_below", 5))

    # skipping behavior (after rehash)
    rehash_skip_shrink_abs = int(preprocess_options.get("rehash_skip_shrink_abs", 2))
    rehash_skip_shrink_ratio = float(preprocess_options.get("rehash_skip_shrink_ratio", 0.05))
    rehash_skip_unchanged = bool(preprocess_options.get("rehash_skip_unchanged", True))

    start_total = time.time()
    N = output_matrix.shape[1]

    # ---------- HASHING ----------
    if verbose:
        print("[filtering] computing hashes")
    hashes, hash_meta = trajectory_hash_batch(
        output_matrix,
        init_horizon,
        pred_horizon,
        target_avg_bucket_size=target_avg_bucket_size,
        ratio_bins_per_override=ratio_bins_per_override,
    )

    # optional hash debug
    hash_debug = None
    if debug_hashing or debug_buckets or verbose:
        try:
            hash_debug = hash_debug_info(hashes, top_k=30)
            if verbose or debug_hashing:
                print("[filtering][hash_debug] unique_hash_count:", hash_debug["unique_hash_count"])
                print("[filtering][hash_debug] most_common_keys (top 10):")
                for m in hash_debug["most_common_keys"][:10]:
                    print(f"   key={m['key']} count={m['count']}")
        except Exception as e:
            if verbose:
                print(f"[filtering][hash_debug] failed: {e}")

    # group trajectories into buckets (pre-rehash)
    bucket_dict = {}
    for idx, h in enumerate(map(tuple, hashes)):
        bucket_dict.setdefault(h, []).append(idx)
    buckets_sorted = sorted(bucket_dict.values(), key=len, reverse=True)

    # save pre-rehash bucket list for comparisons
    buckets_pre_rehash = [list(b) for b in buckets_sorted]
    bucket_sizes_pre = np.array([len(b) for b in buckets_pre_rehash], dtype=int) if buckets_pre_rehash else np.array([], dtype=int)
    if debug_buckets or verbose:
        if bucket_sizes_pre.size:
            print(f"[filtering][bucket_debug][pre_rehash] bucket_count={len(buckets_pre_rehash)}, mean_size={bucket_sizes_pre.mean():.2f}, max_size={bucket_sizes_pre.max()}")

    # ---------- REHASH PASS ----------
    rehash_debug = None
    try:
        if rehash_enabled:
            buckets_sorted_after_rehash, rehash_stats = rehash_large_buckets_using_extra_feature(
                buckets_sorted=buckets_sorted,
                hashes=hashes,
                output_matrix=output_matrix,
                init_horizon=init_horizon,
                pred_horizon=pred_horizon,
                num_outputs=num_outputs or 3,
                rehash_threshold=rehash_threshold,
                rehash_threshold_second=rehash_threshold_second,
                n_bins=rehash_bins,
            )
            rehash_debug = rehash_stats
            if debug_rehash or verbose:
                print(f"[filtering][rehash_debug] rehash pass produced {len(rehash_stats)} reports; buckets before -> {len(buckets_sorted)} after -> {len(buckets_sorted_after_rehash)}")
        else:
            buckets_sorted_after_rehash = buckets_sorted
            rehash_debug = None
    except Exception as e:
        if verbose:
            print(f"[filtering] rehash failed: {e}")
        buckets_sorted_after_rehash = buckets_sorted
        rehash_debug = None

    # print post rehash sizes
    bucket_sizes_post = np.array([len(b) for b in buckets_sorted_after_rehash], dtype=int) if buckets_sorted_after_rehash else np.array([], dtype=int)
    if debug_buckets or verbose:
        if bucket_sizes_post.size:
            print(f"[filtering][bucket_debug][post_rehash] bucket_count={len(buckets_sorted_after_rehash)}, mean_size={bucket_sizes_post.mean():.2f}, max_size={bucket_sizes_post.max()}")
            topk_post = np.sort(bucket_sizes_post)[-10:][::-1]
            print(f"[filtering][bucket_debug][post_rehash] top sizes (post): {topk_post.tolist()}")

    # ---------- MERGE VERY SMALL BUCKETS ----------
    merge_stats = None
    buckets_post_merge = buckets_sorted_after_rehash
    if min_merge_size > 1:
        try:
            merged_buckets, merge_stats = merge_small_buckets(buckets_sorted_after_rehash, hashes, min_size=min_merge_size)
            if merge_stats and (verbose or debug_buckets):
                print(f"[filtering][merge] merged {len(merge_stats)} small buckets into larger buckets; new bucket count: {len(merged_buckets)}")
            buckets_post_merge = merged_buckets
        except Exception as e:
            if verbose:
                print(f"[filtering][merge] merge_small_buckets failed: {e}")
            buckets_post_merge = buckets_sorted_after_rehash

    # ---------- Decide skip set based on rehash reports ----------
    skip_indices = set()
    skipped_original_buckets_info: List[Dict[str, Any]] = []
    if rehash_debug:
        orig_bucket_map = {i: buckets_pre_rehash[i] for i in range(len(buckets_pre_rehash))}
        for rs in rehash_debug:
            bi = int(rs.get("bucket_index", -1))
            orig_size = int(rs.get("original_size", 0))
            largest_sub = int(rs.get("largest_subbucket", orig_size))
            unchanged_flag = bool(rs.get("unchanged_assumed_same", False))
            shrink_abs = orig_size - largest_sub
            shrink_ratio = (orig_size - largest_sub) / float(orig_size) if orig_size > 0 else 0.0
            must_skip = False
            reason = None
            if unchanged_flag and rehash_skip_unchanged:
                must_skip = True
                reason = "unchanged_assumed_same"
            else:
                if shrink_abs < rehash_skip_shrink_abs and shrink_ratio < rehash_skip_shrink_ratio:
                    must_skip = True
                    reason = f"shrink_too_small (abs={shrink_abs}, ratio={shrink_ratio:.3f})"
            if must_skip and bi in orig_bucket_map:
                members = orig_bucket_map[bi]
                for m in members:
                    skip_indices.add(int(m))
                skipped_original_buckets_info.append({
                    "orig_bucket_index": bi,
                    "orig_size": orig_size,
                    "largest_subbucket": largest_sub,
                    "shrink_abs": int(shrink_abs),
                    "shrink_ratio": float(shrink_ratio),
                    "reason": reason,
                    "skipped_members_count": int(len(orig_bucket_map[bi])),
                })

    # ---------- Build final bucket list for filtering (exclude skipped trajectories) ----------
    if skip_indices:
        if verbose or debug_buckets:
            print(f"[filtering][bucket_debug] skipping {len(skip_indices)} trajectories from filtering because rehash did not meaningfully split their original buckets")
        filtered_buckets = []
        for b in buckets_post_merge:
            filtered = [int(i) for i in b if int(i) not in skip_indices]
            if filtered:
                filtered_buckets.append(filtered)
        buckets_sorted_for_filtering = sorted(filtered_buckets, key=len, reverse=True)
    else:
        buckets_sorted_for_filtering = buckets_post_merge

    if debug_buckets or verbose:
        sizes_for_filtering = np.array([len(b) for b in buckets_sorted_for_filtering], dtype=int) if buckets_sorted_for_filtering else np.array([], dtype=int)
        if sizes_for_filtering.size:
            print(f"[filtering][bucket_debug] buckets to be filtered: count={len(buckets_sorted_for_filtering)}, mean_size={sizes_for_filtering.mean():.2f}, max_size={sizes_for_filtering.max()}")
        else:
            print("[filtering][bucket_debug] no buckets to be filtered after applying skip/merge rules")

    # ---------- HASH-AWARE SAMPLING (on buckets_sorted_for_filtering) ----------
    rng = np.random.default_rng(seed)
    total_pairs = N * (N - 1) // 2
    max_samples = min(distance_sample_size, total_pairs)
    sampled_indices = sample_pairs_hash_aware(rng, buckets_sorted_for_filtering, hashes, max_samples)

    # ---------- Prepare shared memory and executor ----------
    executor = None
    shm_main = None
    shm_created = False
    if num_workers > 1 and mp_shared_memory is not None:
        try:
            arr = output_matrix
            shm_main = mp_shared_memory.SharedMemory(create=True, size=arr.nbytes)
            shm_buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm_main.buf)
            shm_buf[:] = arr[:]
            shm_created = True
            shm_name = shm_main.name
        except Exception:
            shm_created = False
            shm_main = None
            shm_name = None
    else:
        shm_name = None

    try:
        if num_workers > 1:
            executor = ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init,
                                           initargs=(shm_name, output_matrix.shape, output_matrix.dtype.str, distance_function))
            if verbose:
                print(f"[filtering] executor started with {num_workers} workers (shared_mem={shm_created})")

        # sampling: find min/max bounds
        min_dist, max_dist, dvals = sample_distance_bounds(
            sampled_indices=sampled_indices,
            output_matrix=output_matrix,
            distance_fn_main=None,
            executor=executor,
            max_samples=max_samples,
            show_progress=show_progress,
            verbose=verbose,
        )

        d_range = max_dist - min_dist if max_dist > min_dist else 1.0

        # ---------- MAIN FILTER LOOP: parallel or sequential ----------
        keep: List[int] = []
        compare_count = 0
        total_buckets = len(buckets_sorted_for_filtering)
        next_bucket_idx = 0
        running_futures = dict()

        if executor is not None:
            initial_submit = min(num_workers, total_buckets)
            for _ in range(initial_submit):
                bucket = buckets_sorted_for_filtering[next_bucket_idx]
                reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                fut = executor.submit(process_bucket_worker, args)
                running_futures[fut] = next_bucket_idx
                next_bucket_idx += 1

            pbar = tqdm(total=total_buckets, desc="Filtering buckets", disable=not show_progress)
            while running_futures:
                done, _ = wait(running_futures.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    bucket_idx = running_futures.pop(fut)
                    try:
                        result = fut.result()
                    except Exception:
                        result = None
                    if result:
                        kept_from_bucket = result.get("kept", [])
                        processed = result.get("processed", 0)
                        compare_count += processed
                        for k in kept_from_bucket:
                            if k not in keep:
                                keep.append(k)
                    pbar.update(1)
                    if next_bucket_idx < total_buckets:
                        bucket = buckets_sorted_for_filtering[next_bucket_idx]
                        reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                        args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                        new_fut = executor.submit(process_bucket_worker, args)
                        running_futures[new_fut] = next_bucket_idx
                        next_bucket_idx += 1
            pbar.close()
        else:
            for bucket in tqdm(buckets_sorted_for_filtering, desc="Filtering buckets", disable=not show_progress):
                reps_idx_snapshot = np.array(keep, dtype=int) if keep else np.array([], dtype=int)
                args = (bucket, reps_idx_snapshot, min_dist, d_range, min_relative_distance, max_relative_similarity)
                result = process_bucket_worker(args)
                if result:
                    kept_from_bucket = result.get("kept", [])
                    processed = result.get("processed", 0)
                    compare_count += processed
                    for k in kept_from_bucket:
                        if k not in keep:
                            keep.append(k)

    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if shm_created and shm_main is not None:
            try:
                shm_main.close()
                shm_main.unlink()
            except Exception:
                pass

    # keep one representative for skipped original buckets (if any)
    if skip_indices:
        for info in skipped_original_buckets_info:
            bi = int(info["orig_bucket_index"])
            members = buckets_pre_rehash[bi]
            if members:
                rep_idx = int(members[0])
                if rep_idx not in keep:
                    keep.append(rep_idx)

    keep = np.array(sorted(set(keep)))
    total_time = time.time() - start_total

    # dvals summary
    dvals_arr = np.array(dvals)
    dvals_summary = {
        "count": int(dvals_arr.size),
        "min": float(dvals_arr.min()) if dvals_arr.size else None,
        "max": float(dvals_arr.max()) if dvals_arr.size else None,
        "mean": float(dvals_arr.mean()) if dvals_arr.size else None,
        "std": float(dvals_arr.std()) if dvals_arr.size else None,
    }

    # Build compact filter_settings to include in meta (only keys that control behavior)
    filter_settings_compact = {
        "method": filter_settings.get("method", "orthogonal"),
        "distance_function": filter_settings.get("distance_function", distance_function),
        "min_relative_distance": filter_settings.get("min_relative_distance", min_relative_distance),
        "max_relative_similarity": filter_settings.get("max_relative_similarity", max_relative_similarity),
        "distance_sample_size": distance_sample_size,
        "seed": seed,
        "ratio_bins_per_override": ratio_bins_per_override,
        "target_avg_bucket_size": target_avg_bucket_size,
        "enable_rehash": rehash_enabled,
        "rehash_threshold": rehash_threshold,
        "rehash_threshold_second": rehash_threshold_second,
        "rehash_bins": rehash_bins,
        "merge_small_buckets_below": min_merge_size,
        "rehash_skip_shrink_abs": rehash_skip_shrink_abs,
        "rehash_skip_shrink_ratio": rehash_skip_shrink_ratio,
        "rehash_skip_unchanged": rehash_skip_unchanged,
    }

    meta: Dict[str, Any] = {
        "total_time_sec": float(total_time),
        "bucket_count": int(len(buckets_sorted_for_filtering)),
        "avg_bucket_size": float(np.mean([len(b) for b in buckets_sorted_for_filtering])) if buckets_sorted_for_filtering else 0.0,
        "comparisons_after_filter": int(compare_count),
        "process_workers": int(num_workers) if num_workers > 1 else 1,
        "sampling_count": int(dvals_summary.get("count", 0)),
        "shared_memory_used": bool(shm_created),
        "filter_settings": filter_settings_compact,
        "dvals_summary": dvals_summary,
        "bucket_stats": (merge_stats if merge_stats else None) or (rehash_debug if rehash_debug else None),
        "hash_debug": hash_debug,
        "rehash_debug": rehash_debug,
        "skipped_original_buckets": (skipped_original_buckets_info if skipped_original_buckets_info else None),
    }

    meta["kept_indices"] = keep.tolist()
    all_idx = np.arange(N, dtype=int)
    removed_idx = np.setdiff1d(all_idx, keep).tolist()
    meta["removed_indices"] = removed_idx
    meta["kept_count"] = int(len(keep))
    meta["removed_count"] = int(len(removed_idx))

    # keep original hash_meta fields (including T_mid)
    meta.update(hash_meta)

    return input_matrix[:, keep], output_matrix[:, keep], meta