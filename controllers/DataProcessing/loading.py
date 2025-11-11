import os
import numpy as np
import pandas as pd
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Union

# Importing preprocessing function
from .preprocess import preprocess_data

def find_compatible_processed_data(cfg, data_run=None, debug=False):
    """
    Searches for compatible preprocessed data. If a matching preprocessed file
    (with preprocess YAML settings identical to current settings according to
    controller.preprocess_match_scope) is found, loads and returns it; otherwise
    processes from the best-matching raw data.

    Behavior:
      - controller.preprocess: mandatory preprocessing settings (used by default for matching)
      - controller.preprocess_options: optional runtime options (e.g., save plots, num_workers)
      - controller.preprocess_match_scope:
          - "mandatory" (default) -> only controller.preprocess is used for matching
          - "all"                 -> controller.preprocess + controller.preprocess_options are used for matching
    """
    data_dir = Path(cfg.experiment.data_dir)

    # Mandatory preprocessing config
    wanted_preprocess = dict(getattr(cfg.controller, "preprocess", {})) or {}
    # Non-mandatory runtime options (do not have to match saved preprocessed data)
    wanted_options = dict(getattr(cfg.controller, "preprocess_options", {})) or {}

    # Decide matching scope: "mandatory" (default) or "all" (include options)
    match_scope = getattr(cfg.controller, "preprocess_match_scope", "mandatory")

    # Build the dict that will be used to compare against saved YAML depending on match_scope
    if match_scope == "all":
        wanted_preprocess_full = dict(wanted_preprocess)
        wanted_preprocess_full.update(wanted_options)
    else:
        wanted_preprocess_full = dict(wanted_preprocess)

    # Fallback for minimal settings if preprocess block is missing
    if not wanted_preprocess:
        for k in ["normalization", "alignment", "control_affine"]:
            wanted_preprocess[k] = getattr(cfg.controller, k, False)
        wanted_preprocess["initialization_horizon"] = cfg.controller.initialization_horizon
        wanted_preprocess["prediction_horizon"] = cfg.controller.prediction_horizon
        wanted_preprocess["num_inputs"] = cfg.controller.num_inputs
        wanted_preprocess["num_outputs"] = cfg.controller.num_outputs
        # Update full desired if match_scope == all
        if match_scope == "all":
            wanted_preprocess_full = dict(wanted_preprocess)
            wanted_preprocess_full.update(wanted_options)

    debug_log = []

    # Build candidate data folders
    if data_run:
        candidate_dirs = [data_dir / data_run]
        debug_log.append(f"Restricting search to provided data_run: {data_run}")
    else:
        candidate_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
        debug_log.append(f"Found {len(candidate_dirs)} candidate run folders under {data_dir}")

    best_match = None
    run_folder_checked = False

    for run_folder in candidate_dirs:
        if not run_folder.exists():
            debug_log.append(f"Run folder {run_folder} does not exist.")
            continue

        run_folder_checked = True
        npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
        if not npy_files:
            debug_log.append(f"No inputs_outputs*.npy files found in {run_folder}")
            continue

        for cfile in npy_files:
            cfg_file = cfile.parent / "run_config.yaml"
            if not cfg_file.exists():
                debug_log.append(f"Missing run_config.yaml in {cfile.parent}")
                continue

            with open(cfg_file) as f:
                rcfg = yaml.safe_load(f)
            # Check frequency compatibility
            freq_ok = (
                rcfg.get('experiment', {}).get('simulation_freq_hz') == cfg.experiment.simulation_freq_hz and
                rcfg.get('experiment', {}).get('control_freq_hz') == cfg.experiment.control_freq_hz
            )
            if not freq_ok:
                debug_log.append(
                    f"Incompatible frequencies in {cfg_file}: "
                    f"Expected simulation_freq_hz={cfg.experiment.simulation_freq_hz}, "
                    f"control_freq_hz={cfg.experiment.control_freq_hz}; "
                    f"Found simulation_freq_hz={rcfg.get('experiment', {}).get('simulation_freq_hz')}, "
                    f"control_freq_hz={rcfg.get('experiment', {}).get('control_freq_hz')}"
                )
                continue

            # Search preprocessed
            processed_dir = cfile.parent / "preprocessed"
            matching_preprocessed = []
            if processed_dir.exists():
                yaml_files = sorted(processed_dir.glob("*.yaml"))
                for yfile in yaml_files:
                    npy_file = yfile.with_suffix('.npy')
                    if not npy_file.exists():
                        debug_log.append(f"Preprocessed YAML {yfile} found, but missing NPY file {npy_file}")
                        continue
                    with open(yfile) as pf:
                        pcfg = yaml.safe_load(pf)

                    # Extract saved mandatory preprocess and options
                    actual_preprocess = pcfg.get('preprocessing', {}) or {}
                    actual_options = pcfg.get('preprocess_options', {}) or {}

                    if match_scope == "all":
                        actual_preprocess_full = dict(actual_preprocess)
                        actual_preprocess_full.update(actual_options)
                    else:
                        actual_preprocess_full = dict(actual_preprocess)

                    # Compare only the keys present in wanted_preprocess_full (exact equality required for those keys)
                    keys_to_check = set(wanted_preprocess_full.keys()).union(set(actual_preprocess_full.keys()))
                    mismatches = [k for k in keys_to_check if wanted_preprocess_full.get(k) != actual_preprocess_full.get(k)]
                    if not mismatches:
                        matching_preprocessed.append((npy_file, pcfg, yfile))
                    else:
                        debug_log.append(
                            f"Preprocessed config mismatch in {yfile}: mismatched keys {mismatches} "
                            f"expected vs found = "
                            f"{ {k: (wanted_preprocess_full.get(k), actual_preprocess_full.get(k)) for k in mismatches} }"
                        )

            if matching_preprocessed:
                matching_preprocessed.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                npy_file, pcfg, yfile = matching_preprocessed[0]
                loaded = np.load(npy_file, allow_pickle=True)
                if hasattr(loaded, "item"):
                    loaded = loaded.item()
                if debug:
                    print("\n".join(debug_log))
                return loaded, pcfg

            if best_match is None:
                # Only keep the first eligible raw as fallback
                best_match = cfile

    if best_match:
        # Preprocess & save results for future reuse
        data = np.load(best_match)
        out_dir = Path(best_match).parent / "preprocessed"
        out_dir.mkdir(exist_ok=True)
        now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

        # ensure we pass save paths so preprocess_data can write files
        npy_path = out_dir / f"preprocessed_{now_str}.npy"
        yaml_path = out_dir / f"preprocessed_{now_str}.yaml"

        processed, preprocessing_log = preprocess_data(data, cfg, out_dir, now_str, verbose=True, save_paths={"npy": str(npy_path), "yaml": str(yaml_path)})

        # Save YAML with both preprocessing (mandatory) and preprocess_options (non-mandatory)
        preprocess_options = dict(getattr(cfg.controller, "preprocess_options", {})) or {}
        with open(yaml_path, "w") as f:
            yaml.dump({"preprocessing": wanted_preprocess, "preprocess_options": preprocess_options, "created": now_str}, f)

        if debug:
            print("\n".join(debug_log))
        return processed, {"preprocessing": wanted_preprocess, "preprocess_options": preprocess_options}

    # Gather summary for the error
    if not run_folder_checked:
        debug_log.append(f"No run folders found or accessible in {data_dir}")

    error_message = (
        f"No compatible data found in {data_dir}\n\n"
        "Debug summary of why no compatible data was found:\n"
        + "\n".join(debug_log)
    )
    raise FileNotFoundError(error_message)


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

