import os
import sys
import warnings
import logging
from typing import Optional, Tuple, Sequence, Dict, Any

import numpy as np

# distance_function_selector lives at package root (same place as preprocess.py / distance_functions.py)
# from the filtering subpackage we go up two levels: mypkg.data_processing.filtering -> mypkg
from controllers.data_processing.distance_functions import distance_function_selector

# Try to import shared_memory; gracefully degrade if not available.
try:
    from multiprocessing import shared_memory as mp_shared_memory
except Exception:
    mp_shared_memory = None

# Worker-side globals required by ProcessPoolExecutor initializer.
_OUTPUT_MATRIX = None
_DISTANCE_FN = None
_WORKER_SHM = None


def _worker_init(shm_name_or_none: Optional[str], shape: Tuple[int, ...], dtype_str: str, distance_fn_name: str):
    """
    Initialize worker process:
      - suppress stdout/stderr to keep tqdm clean
      - attach to shared memory if provided
      - set the distance function
    """
    global _OUTPUT_MATRIX, _DISTANCE_FN, _WORKER_SHM

    # reduce noise in worker processes
    try:
        devnull = open(os.devnull, "w")
        sys.stdout = devnull
        sys.stderr = devnull
    except Exception:
        pass

    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.WARNING)

    # set distance function inside worker
    _DISTANCE_FN = distance_function_selector(distance_fn_name)

    # attach to shared memory if available
    if shm_name_or_none and mp_shared_memory is not None:
        try:
            _WORKER_SHM = mp_shared_memory.SharedMemory(name=shm_name_or_none)
            _OUTPUT_MATRIX = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=_WORKER_SHM.buf)
            return
        except Exception:
            _WORKER_SHM = None
            _OUTPUT_MATRIX = None
            return

    _OUTPUT_MATRIX = None
    return


def compute_dist_pair_worker(pair: Tuple[int, int]) -> Optional[float]:
    """
    Worker function to compute distance for a pair of indices using worker-local globals.
    Returns float distance or None if worker couldn't compute (e.g., no shared matrix).
    """
    i, j = pair
    if _OUTPUT_MATRIX is None or _DISTANCE_FN is None:
        return None
    d = _DISTANCE_FN(_OUTPUT_MATRIX[:, i], _OUTPUT_MATRIX[:, j][:, None])
    return float(np.mean(d)) if hasattr(d, "__len__") else float(d)


def process_bucket_worker(args: Tuple[Sequence[int], Sequence[int], float, float, float, float]) -> Dict[str, Any]:
    """
    Worker to process a single bucket sequentially.
    Args:
      args = (bucket_indices, reps_idx_snapshot, min_dist, d_range, min_rel, max_rel)
    Returns:
      dict with 'kept' and 'processed'
    """
    bucket, reps_idx_snapshot, min_dist, d_range, min_rel, max_rel = args
    kept_local = []
    if len(bucket) == 0:
        return {"kept": [], "processed": 0}
    rep = bucket[0]
    kept_local.append(int(rep))

    processed = 0
    for i in bucket[1:]:
        processed += 1
        candidate = _OUTPUT_MATRIX[:, i]
        add = True
        for j in reps_idx_snapshot:
            try:
                dist = _DISTANCE_FN(candidate, _OUTPUT_MATRIX[:, j][:, None])
            except Exception:
                continue
            dval = float(np.mean(dist)) if hasattr(dist, "__len__") else float(dist)
            rel_dist = (dval - min_dist) / d_range
            if rel_dist < min_rel or rel_dist > max_rel:
                add = False
                break
        if add:
            kept_local.append(int(i))
    return {"kept": kept_local, "processed": processed}