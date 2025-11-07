import os
import numpy as np
import pandas as pd
import yaml
import datetime
from pathlib import Path
from typing import Optional, List, Union

# Importing preprocessing function
from .preprocess import preprocess_data

def find_compatible_processed_data(self):
    """
    Searches for compatible preprocessed data. If a matching preprocessed file
    (preprocess YAML settings identical to current settings) is found,
    loads and returns it; otherwise processes from the best-matching raw data.
    """
    # Get directory and (optionally) a specific run
    data_dir = Path(self.cfg.experiments.data_dir)
    data_run = getattr(self.cfg.experiments, "data_run", None)

    # Compose which preprocess config to use for matching
    wanted_preprocess = dict(getattr(self.cfg.controller, "preprocess", {}))
    if not wanted_preprocess:
        # Use fallback for typical minimal controller settings if preprocess block not present
        for k in ["normalization", "alignment", "control_affine"]:
            wanted_preprocess[k] = getattr(self.cfg.controller, k, False)
        wanted_preprocess["initialization_horizon"] = self.cfg.controller.initialization_horizon
        wanted_preprocess["prediction_horizon"] = self.cfg.controller.prediction_horizon
        wanted_preprocess["num_inputs"] = self.cfg.controller.num_inputs
        wanted_preprocess["num_outputs"] = self.cfg.controller.num_outputs

    # Build candidate data folders
    if data_run:
        candidate_dirs = [data_dir / data_run]
    else:
        candidate_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])

    best_match = None

    for run_folder in candidate_dirs:
        # Find all matching raw input npy files
        npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
        for cfile in npy_files:
            cfg_file = cfile.parent / "run_config.yaml"
            if not cfg_file.exists():
                continue
            with open(cfg_file) as f:
                rcfg = yaml.safe_load(f)

            # Compare for compatibility
            if (
                rcfg.get('experiment', {}).get('simulation_freq_hz') != self.cfg.experiments.simulation_freq_hz or
                rcfg.get('experiment', {}).get('control_freq_hz') != self.cfg.experiments.control_freq_hz
            ):
                continue

            # Search for ALL matching preprocessed versions
            processed_dir = cfile.parent / "preprocessed"
            matching_preprocessed = []
            if processed_dir.exists():
                yaml_files = sorted(processed_dir.glob("*.yaml"))
                for yfile in yaml_files:
                    npy_file = yfile.with_suffix('.npy')
                    if not npy_file.exists(): continue
                    with open(yfile) as pf:
                        pcfg = yaml.safe_load(pf)
                    actual_preprocess = pcfg.get('preprocessing', {})
                    # Robust deep comparison (allow for missing keys/ordering)
                    keys_to_check = set(wanted_preprocess.keys()).union(set(actual_preprocess.keys()))
                    if all(wanted_preprocess.get(k) == actual_preprocess.get(k) for k in keys_to_check):
                        matching_preprocessed.append((npy_file, pcfg, yfile))

            if matching_preprocessed:
                # Pick the most recent file
                matching_preprocessed.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                npy_file, pcfg, yfile = matching_preprocessed[0]
                loaded = np.load(npy_file, allow_pickle=True)
                # if produced with np.save(dict(...)) use .item() to unwrap
                if hasattr(loaded, "item"):
                    loaded = loaded.item()
                return loaded, pcfg

            # fallback: best candidate raw if not found
            if best_match is None:
                best_match = cfile

    if best_match:
        # Preprocess & save results for future reuse
        data = np.load(best_match)
        processed, preprocessing_log = preprocess_data(data, self.cfg, verbose=True)
        out_dir = Path(best_match).parent / "preprocessed"
        out_dir.mkdir(exist_ok=True)
        now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        data_file = out_dir / f"preprocessed_{now_str}.npy"
        yaml_file = out_dir / f"preprocessed_{now_str}.yaml"
        np.save(data_file, processed)
        with open(yaml_file, "w") as f:
            yaml.dump({"preprocessing": wanted_preprocess, "created": now_str}, f)
        return processed, {"preprocessing": wanted_preprocess}

    raise FileNotFoundError(f"No compatible data found in {data_dir}")


def read_data(
    filename: str,
    drone_indexes: Optional[List[int]] = None,
    dtype: Union[str, np.dtype] = np.float64,
    use_cache: bool = True,
    mmap_mode: Optional[str] = "r",
) -> Union[np.ndarray, List[np.ndarray]]:
    """
    Fast CSV reader for drone data with optional .npy caching.

    - filename: path to CSV file (must have a header row).
    - drone_indexes: list of drone indices to return. If None return all rows.
                     If a single-element list, returns a single ndarray (for backward compatibility).
    - dtype: numpy dtype to use (default np.float32). Use np.float64 if you need higher precision.
    - use_cache: if True, save/load a .npy cache next to the csv (same name but .{dtype}.npy).
    - mmap_mode: passed to np.load when loading cached .npy. Use "r" to memory-map the file (zero-copy).
                 Set to None to load into memory.

    Returns:
        If drone_indexes is a single index (or list of length 1), returns np.ndarray for that index's rows.
        Otherwise returns a list of arrays matching drone_indexes order.
    """
    if drone_indexes is None:
        drone_indexes = [0]

    # Build cache filename from csv name and dtype
    try:
        dt = np.dtype(dtype)
        dtype_name = dt.name
    except Exception:
        dtype_name = str(dtype)

    cache_file = None
    if use_cache:
        base, ext = os.path.splitext(filename)
        cache_file = f"{base}.{dtype_name}.npy"

    # If cache exists and is up-to-date, load it (memory-mapped if requested)
    if use_cache and cache_file and os.path.exists(cache_file):
        try:
            csv_mtime = os.path.getmtime(filename)
            cache_mtime = os.path.getmtime(cache_file)
            if cache_mtime >= csv_mtime:
                arr = np.load(cache_file, mmap_mode=mmap_mode)
                results = []
                if drone_indexes is None:
                    rows = arr
                    return rows
                for idx in drone_indexes:
                    sel = arr[arr[:, 1] == idx]
                    results.append(sel.astype(dt, copy=False))
                if len(results) == 1:
                    return results[0]
                return results
        except Exception:
            pass  # fall back to CSV parsing

    # No usable cache -> parse CSV with pandas
    try:
        df = pd.read_csv(filename, header=0)
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.dropna(how="all")
        df = df.dropna(how="any")
        data_matrix = df.to_numpy(dtype=dtype)
    except Exception:
        import csv
        data_rows = []
        with open(filename, "r") as csvfile:
            csvreader = csv.reader(csvfile, delimiter=",")
            header = next(csvreader)  # skip header row
            for row in csvreader:
                if row and any(cell.strip() for cell in row):
                    data_rows.append(row)
        data_matrix = np.array(data_rows, dtype=dtype)

    # Write cache
    if use_cache and cache_file:
        try:
            np.save(cache_file, data_matrix, allow_pickle=False)
        except Exception:
            pass

    results = []
    for idx in drone_indexes:
        sel = data_matrix[data_matrix[:, 1] == idx]
        if sel.dtype != np.dtype(dtype):
            sel = sel.astype(dtype, copy=False)
        results.append(sel)
    if len(results) == 1:
        return results[0]
    return results

