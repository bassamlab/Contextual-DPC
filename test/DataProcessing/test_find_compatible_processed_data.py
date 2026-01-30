import os
import time
import shutil
import uuid
import numpy as np
import numpy.testing as npt
import yaml
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from dataset.trajectory_dataset import TrajectoryDataset


def make_cfg(data_dir: Path, simulation_freq_hz=1000, control_freq_hz=250, preprocess=None):
    """
    Build an OmegaConf DictConfig compatible with both find_compatible_processed_data
    (attribute access) and preprocess_data (mapping-style access).
    """
    controller = {
        "preprocess": preprocess if preprocess is not None else {},
        "preprocess_options": {},
        "preprocess_match_scope": "mandatory",
        "initialization_horizon": 5,
        "prediction_horizon": 10,
        "num_inputs": 4,
        "num_outputs": 3,
        "normalization": False,
        "alignment": False,
        "control_affine": False,
    }

    experiment = {
        "data_dir": str(data_dir),
        "simulation_freq_hz": simulation_freq_hz,
        "control_freq_hz": control_freq_hz,
    }

    cfg = OmegaConf.create({"controller": controller, "experiment": experiment})
    return cfg


def _assert_processed_equal(expected, actual):
    """
    Recursively assert that the processed object saved to disk (expected)
    and the object returned by find_compatible_processed_data (actual)
    are equivalent.

    - numpy arrays are compared with assert_array_equal
    - lists/tuples are compared element-wise
    - dict keys must match and values compared recursively
    - scalars compared with ==
    """
    assert type(expected) == type(actual) or (
        isinstance(expected, (list, tuple, np.ndarray)) and isinstance(actual, (list, tuple, np.ndarray))
    ), f"Type mismatch: {type(expected)} vs {type(actual)}"

    if isinstance(expected, np.ndarray):
        npt.assert_array_equal(expected, actual)
        return

    if isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual), f"Length mismatch: {len(expected)} != {len(actual)}"
        for e, a in zip(expected, actual):
            _assert_processed_equal(e, a)
        return

    if isinstance(expected, dict):
        assert set(expected.keys()) == set(actual.keys()), f"Key mismatch: {set(expected.keys())} vs {set(actual.keys())}"
        for k in expected:
            _assert_processed_equal(expected[k], actual[k])
        return

    # Fallback scalar comparison
    assert expected == actual, f"Value mismatch: {expected} != {actual}"


def test_find_compatible_processed_data_loads_matching_preprocessed_in_project_data_dir():
    """
    Create a fake run folder under the project's data/drone directory (not the pytest tmp dir),
    populate it with the expected files (inputs_outputs*.npy, run_config.yaml and preprocessed manifest),
    and verify find_compatible_processed_data returns the preprocessed object instead of running preprocessing.

    Also verify that the saved processed object and the loaded processed object are identical.
    """
    # Discover repository root relative to this test file and target the project's data/drone folder
    repo_root = Path(__file__).resolve().parents[2]
    project_data_dir = repo_root / "data" / "drone"
    project_data_dir.mkdir(parents=True, exist_ok=True)

    # Create a unique run folder name to avoid colliding with real runs
    run_name = f"test_run_{os.getpid()}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    run_folder = project_data_dir / run_name
    try:
        run_folder.mkdir(parents=True, exist_ok=False)

        # Create a raw inputs_outputs file (the loader will look for inputs_outputs*.npy)
        raw_npy = run_folder / "inputs_outputs_01.npy"
        raw_sample = np.arange(12).reshape(3, 4).astype(np.float64)
        np.save(raw_npy, raw_sample)

        # Create a run_config.yaml that has matching frequencies
        rcfg = {
            "experiment": {
                "simulation_freq_hz": 1000,
                "control_freq_hz": 250,
            }
        }
        with open(run_folder / "run_config.yaml", "w") as f:
            yaml.safe_dump(rcfg, f)

        # Create preprocessed folder and files
        preprocessed_dir = run_folder / "preprocessed"
        preprocessed_dir.mkdir(exist_ok=True)

        # Create a simple processed data dict and save as npy
        # Use numpy arrays for matrices to ensure identical persisted types
        processed_obj = {
            "input_matrix": np.arange(8).reshape(4, 2),
            "output_matrix": np.arange(6).reshape(3, 2),
            "preprocess_config": {"remove_duplicates": True},
            "preprocess_options": {"save_preprocess_plots": False},
            "preprocess_params": {"num_inputs": 4, "num_outputs": 3},
        }
        pre_npy = preprocessed_dir / "preprocessed_2025-11-18T00-00-00.npy"
        np.save(pre_npy, processed_obj, allow_pickle=True)

        # Save a yaml manifest that the loader will read.
        # IMPORTANT: this key name ("preprocessing") is what find_compatible_processed_data expects in the saved YAML.
        manifest = {"preprocessing": {"remove_duplicates": True}}
        manifest_yaml = preprocessed_dir / "preprocessed_2025-11-18T00-00-00.yaml"
        with open(manifest_yaml, "w") as f:
            yaml.safe_dump(manifest, f)

        # Make cfg that points to our project data_dir and includes matching preprocess config
        cfg = make_cfg(project_data_dir, preprocess=manifest["preprocessing"])

        # Run the function under test (it should find and load the preprocessed .npy, not run preprocess_data)
        trajectory_dataset = TrajectoryDataset(cfg)
        loaded, pcfg = trajectory_dataset.find_compatible_processed_data(cfg, data_run=run_name, debug=False)

        # Basic structure assertions
        assert isinstance(loaded, dict) or hasattr(loaded, "get"), "processed object should be dict-like"
        assert isinstance(pcfg, dict)
        assert pcfg.get("preprocessing") == manifest["preprocessing"]

        # Detailed content check: saved processed_obj must equal the loaded object
        # Note: np.load may return numpy arrays for nested data; compare elementwise
        # If loaded items are lists instead of arrays, the recursive comparator handles that.
        # Because we saved with allow_pickle=True, np.load should return the same structure.
        # Load the original file directly to get the 'expected' object exactly as saved on disk
        expected = np.load(pre_npy, allow_pickle=True).item()
        _assert_processed_equal(expected, loaded)

    finally:
        # Clean up the test run folder we created under the project's data/drone
        # This ensures tests don't leave artifacts in the repository's data folder.
        try:
            if run_folder.exists():
                shutil.rmtree(run_folder)
        except Exception:
            # best-effort cleanup; don't fail the test because cleanup failed
            pass


if __name__ == "__main__":
    pytest.main([os.path.abspath(__file__)])