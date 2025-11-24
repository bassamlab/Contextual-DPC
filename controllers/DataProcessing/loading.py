import os
from copy import copy

import numpy as np
import pandas as pd
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Union, Any, Dict
from copy import copy

# Importing preprocessing function
from .preprocess import preprocess_data

def _load_controller_options(controller_cfg: Dict[str, Any]):
    """"
    Loads manditory controller configurations ands adds them to the full preprocess config
    """
    manditory_controller_cfgs = getattr(controller_cfg.preprocess, "controller_configs", {})
    full_preprocess_config = dict(copy(controller_cfg.preprocess))
    controller_config = {}
    for config in manditory_controller_cfgs:
        controller_config[config] = getattr(controller_cfg, config, None)
    full_preprocess_config['controller'] = controller_config
    return full_preprocess_config

def find_compatible_processed_data(cfg, data_run=None, verbose=False):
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

    # ------------------------------------------------------------------------------
    # Setting up configurations
    # ------------------------------------------------------------------------------
    data_dir = Path(cfg.experiment.data_dir)

    # Loading verbose setting
    verbose = getattr(cfg.controller.preprocess_options, "loading_verbose", verbose)
    if verbose:
        print('[Data Loading] starting data loading')
    debug_log = []

    # Mandatory preprocessing config
    wanted_preprocess = _load_controller_options(cfg.controller)

    # Build candidate data folders
    if data_run:
        candidate_dirs = [data_dir / data_run]
        debug_log.append(f"Restricting search to provided data_run: {data_run}")
    else:
        try:
            candidate_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])
            debug_log.append(f"Found {len(candidate_dirs)} candidate run folders under {data_dir}")
        except Exception as e:
            candidate_dirs = []
            debug_log.append(f"Failed to list data_dir {data_dir}: {e!r}")

    if verbose:
        print(f"[Data Loading] Candidate run folders: {candidate_dirs}")

    # ------------------------------------------------------------------------------
    # Testing and loading candidates
    # ------------------------------------------------------------------------------

    # Tracking variables
    best_match = None
    run_folder_checked = False
    for run_folder in candidate_dirs:
        # Check for folder
        if not run_folder.exists():
            debug_log.append(f"Run folder {run_folder} does not exist.")
            continue
        run_folder_checked = True

        # Check for data
        npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
        debug_log.append(f"Checking run folder {run_folder}: found {len(npy_files)} inputs_outputs*.npy files")
        if not npy_files:
            debug_log.append(f"No inputs_outputs*.npy files found in {run_folder}")
            continue

        # iterating of preprocess files
        for cfile in npy_files:
            debug_log.append(f"Examining candidate raw/preprocessed base file: {cfile.name}")
            cfg_file = cfile.parent / "run_config.yaml"

            # Checking for existence configuration
            if not cfg_file.exists():
                debug_log.append(f"Missing run_config.yaml in {cfile.parent}")
                continue

            # Loading configuration
            try:
                with open(cfg_file) as f:
                    rcfg = yaml.safe_load(f) or {}
            except Exception as e:
                debug_log.append(f"Failed to read {cfg_file}: {e!r}")
                continue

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
            else:
                debug_log.append(f"Frequencies match for {cfg_file}")

            # Search preprocessed
            processed_dir = cfile.parent / "preprocessed"
            matching_preprocessed = []
            debug_log.append(f"Looking for preprocessed files in {processed_dir}")
            if processed_dir.exists():
                # Checking preprocessed directories
                yaml_files = sorted(processed_dir.glob("*.yaml"))
                debug_log.append(f"Found {len(yaml_files)} yaml files in preprocessed dir")
                for yfile in yaml_files:
                    # Iterating over configuration files
                    npy_file = yfile.with_suffix('.npy')
                    if not npy_file.exists():
                        debug_log.append(f"Preprocessed YAML {yfile} found, but missing NPY file {npy_file}")
                        continue
                    try:
                        with open(yfile) as pf:
                            actual_preprocess = yaml.safe_load(pf) or {}
                    except Exception as e:
                        debug_log.append(f"Failed to read preprocessed yaml {yfile}: {e!r}")
                        continue

                    # Compare only the keys present in wanted_preprocess_full and actual_preprocess_full (exact equality required for those keys)
                    keys_to_check = set(wanted_preprocess.keys()).union(set(actual_preprocess.keys()))
                    mismatches = [k for k in keys_to_check if
                                  wanted_preprocess.get(k) != actual_preprocess.get(k)]
                    if not mismatches:
                        debug_log.append(f"Preprocessed file {npy_file} matches desired preprocess settings")
                        matching_preprocessed.append((npy_file, pcfg, yfile))
                    else:
                        debug_log.append(
                            f"Preprocessed config mismatch in {yfile}: mismatched keys {mismatches} "
                            f"expected vs found = "
                            f"{ {k: (wanted_preprocess.get(k), actual_preprocess.get(k)) for k in mismatches} }"
                        )

            # Selecting and loading the most recent preprocessed file
            if matching_preprocessed:
                matching_preprocessed.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                npy_file, pcfg, yfile = matching_preprocessed[0]
                debug_log.append(f"Selected preprocessed file {npy_file} (yaml {yfile}) -- loading")
                try:
                    loaded = np.load(npy_file, allow_pickle=True)
                    # if it's a saved dict or object, try to extract it
                    if hasattr(loaded, "item"):
                        try:
                            loaded_item = loaded.item()
                            loaded = loaded_item
                            debug_log.append(f"Loaded object from {npy_file} via .item()")
                        except Exception:
                            debug_log.append(f"Loaded array-like from {npy_file}; .item() failed or not applicable")
                    # Add info about loaded type/shape without trying to be too intrusive
                    try:
                        info = f"type={type(loaded)}, "
                        if isinstance(loaded, np.ndarray):
                            info += f"shape={loaded.shape}, dtype={loaded.dtype}"
                        else:
                            info += f"repr_len={len(repr(loaded))}"
                        debug_log.append(f"Loaded preprocessed data info: {info}")
                    except Exception:
                        pass
                except Exception as e:
                    debug_log.append(f"Failed to load preprocessed npy {npy_file}: {e!r}")
                    continue

                if verbose:
                    print("\n".join(debug_log))
                return loaded, pcfg

            # No correct data has been found, but data is compatible
            if best_match is None:
                # Only keep the first eligible raw as fallback
                best_match = cfile
                debug_log.append(f"No matching preprocessed found yet; keeping {best_match} as fallback raw file")

    # ------------------------------------------------------------------------------
    # Running preprocessing
    # ------------------------------------------------------------------------------
    # No matching preprocess results exist
    if best_match:
        # Preprocess & save results for future reuse
        debug_log.append(f"No matching preprocessed found. Will preprocess raw file {best_match}")
        data = np.load(best_match)
        out_dir = Path(best_match).parent / "preprocessed"
        out_dir.mkdir(exist_ok=True)
        now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

        # ensure we pass save paths so preprocess_data can write files
        npy_path = out_dir / f"preprocessed_{now_str}.npy"
        yaml_path = out_dir / f"preprocessed_{now_str}.yaml"
        debug_log.append(f"Preprocessing output paths: npy={npy_path}, yaml={yaml_path}")

        if verbose:
            print("[Data Loading] calling preprocess_data with verbose=True")

        # Running preprocessing pipeline
        processed, preprocessing_log = preprocess_data(
            data,
            cfg,
            out_dir,
            now_str,
            verbose=True,
            save_paths={"npy": str(npy_path), "yaml": str(yaml_path)}
        )
        debug_log.append("preprocess_data returned; adding wanted_preprocess to return metadata")

        if verbose:
            print("\n".join(debug_log))
        return processed, {"preprocessing": wanted_preprocess} # todo nothing is done with the debug_log, implementation of central debugger needs to be done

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
    # Allow runtime control of verbosity for read_data via environment variable:
    env_verbose = os.getenv("DATA_LOADING_VERBOSE", "0").lower() in ("1", "true", "yes")

    def _dbg(msg):
        if env_verbose:
            print(f"[Data Loading][read_data] {msg}")

    if drone_indexes is None:
        drone_indexes = [0]

    _dbg(
        f"read_data called filename={filename}, drone_indexes={drone_indexes}, dtype={dtype}, use_cache={use_cache}, mmap_mode={mmap_mode}")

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
        _dbg(f"Computed cache_file={cache_file}")

    # If cache exists and is up-to-date, load it (memory-mapped if requested)
    if use_cache and cache_file and os.path.exists(cache_file):
        try:
            csv_mtime = os.path.getmtime(filename)
            cache_mtime = os.path.getmtime(cache_file)
            _dbg(f"csv_mtime={csv_mtime}, cache_mtime={cache_mtime}")
            if cache_mtime >= csv_mtime:
                _dbg("Cache is up-to-date; loading from cache")
                arr = np.load(cache_file, mmap_mode=mmap_mode)
                results = []
                if drone_indexes is None:
                    rows = arr
                    _dbg(f"Returning entire cached array shape={getattr(arr, 'shape', 'unknown')}")
                    return rows
                for idx in drone_indexes:
                    sel = arr[arr[:, 1] == idx]
                    _dbg(f"Selected {sel.shape[0]} rows for drone idx={idx} from cache")
                    results.append(sel.astype(dt, copy=False))
                if len(results) == 1:
                    return results[0]
                return results
            else:
                _dbg("Cached file is older than CSV; will reparse CSV")
        except Exception as e:
            _dbg(f"Failed to load/validate cache file {cache_file}: {e!r}")
            # fall back to CSV parsing

    # No usable cache -> parse CSV with pandas
    try:
        _dbg("Parsing CSV with pandas")
        df = pd.read_csv(filename, header=0)
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.dropna(how="all")
        df = df.dropna(how="any")
        data_matrix = df.to_numpy(dtype=dtype)
        _dbg(f"Pandas parsed CSV: resulting shape={data_matrix.shape}, dtype={data_matrix.dtype}")
    except Exception as e:
        _dbg(f"Pandas parsing failed: {e!r}; falling back to manual CSV parsing")
        import csv
        data_rows = []
        with open(filename, "r") as csvfile:
            csvreader = csv.reader(csvfile, delimiter=",")
            try:
                header = next(csvreader)  # skip header row
                _dbg(f"CSV header: {header}")
            except StopIteration:
                header = []
                _dbg("CSV is empty or missing header")
            for row in csvreader:
                if row and any(cell.strip() for cell in row):
                    data_rows.append(row)
        try:
            data_matrix = np.array(data_rows, dtype=dtype)
            _dbg(f"Manual CSV parsing produced array shape={data_matrix.shape}")
        except Exception as e2:
            _dbg(f"Failed to construct numpy array from parsed rows: {e2!r}")
            raise

    # Write cache
    if use_cache and cache_file:
        try:
            np.save(cache_file, data_matrix, allow_pickle=False)
            _dbg(f"Saved cache to {cache_file}")
        except Exception as e:
            _dbg(f"Failed to save cache to {cache_file}: {e!r}")

    results = []
    for idx in drone_indexes:
        sel = data_matrix[data_matrix[:, 1] == idx]
        _dbg(f"Selected {sel.shape[0]} rows for drone idx={idx} after parsing")
        if sel.dtype != np.dtype(dtype):
            sel = sel.astype(dtype, copy=False)
            _dbg(f"Coerced selection dtype to {dtype}")
        results.append(sel)
    if len(results) == 1:
        return results[0]
    return results