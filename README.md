# Trajectory-Following Controllers for Autonomous Vehicles

## Multisurface racing with DPC

This branch is the DPC code of "Data-Driven Predictive Control for Autonomous Racing under Varying Friction" (Beerwerth,
Tischbein, Alrifaee): a DPC on pooled data recorded at different friction levels, with contextual sampling of the trajectory
columns and an optional slack on the past inputs (used on the vehicles). The paper's experiments, data, results and figures are
in [multisurface-racing-with-dpc](https://github.com/BeerwerthJulius2/multisurface-racing-with-dpc), which includes this branch as
the submodule `external/dpc`; its README describes how to reproduce each figure and table. The simulation setting is the
controller config `multisurface_sim` (`+experiment=vehicle_dpc_eval_multisurface controller=multisurface_sim`); the vehicle
experiments ran this code inside a ROS2 node of the CPM Lab.

```
@unpublished{beerwerth2026datadriven,
  title={Data-Driven Predictive Control for Autonomous Racing under Varying Friction},
  author={Beerwerth, Julius and Tischbein, Julius and Alrifaee, Bassam},
  note={Manuscript in preparation},
  year={2026}
}
```

Research code for data-driven trajectory-following controllers in simulation. The repository is designed for:
- Reproducible experiments
- Easy onboarding for new students
- Modular integration with simulation environments (e.g., [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym))

---

## Table of Contents
- [Quick Start](#quick-start)
- [Developer Setup](#developer-setup)
- [Project Structure](#project-structure)
- [Hydra Configuration](#hydra-configuration)
- [Outputs](#outputs)
- [Preprocessing](#preprocessing)
- [Evaluation](#evaluation)
- [Scenarios](#scenarios)
- [Dependencies](#dependencies)
- [License](#license)

---

## Quick Start

### Run your first experiment
1. Collect data:
   ```bash
   python -m experiment.main +experiment=vehicle_collect_data
   ```
   This configuration will:
   - Use the settings in `experiment/config/experiment/vehicle_collect_data.yaml`
   - Apply default data collection settings

   Outputs are stored under:
   ```
   outputs/single/yyyy-mm-dd-HH-MM-SS_+experiment=vehicle_collect_data
   ```

2. Promote a run to the data directory:
   - If the run looks acceptable, move it to `data` (configured via `experiment.data_dir`) and give it a descriptive name:
     ```
     data/vehicle/your_run
     ```

3. Train/run a DPC experiment:
   ```bash
   python -m experiment.main +experiment=vehicle_dpc_eval
   ```
   This uses the current Hydra config. You can customize configs and overrides as needed (see “Hydra configuration” below).

---

## Developer Setup

1. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Install the local package in editable mode:
   ```bash
   pip install -e .
   ```
4. If you are using ROS2, build this package with your usual `colcon` workflow (package name: `cpm_lab_dpc_core`).

---

## Project Structure
Current top-level layout:
```
cpm_lab_dpc_core/
├── controller/             # Controller implementations (DPC, MPC, base)
│   ├── base/
│   ├── drone_dpc/
│   ├── drone_mpc/
│   └── vehicle_dpc/
├── cpm_lab_dpc_core/        # ROS2 Python package
├── data/                   # Collected runs promoted for reuse
├── dataset/                # Prepared datasets and artifacts
├── evaluation/             # Evaluation and plotting scripts
├── experiment/             # Hydra experiments and entry point
│   ├── config/             # Hydra configuration groups
│   ├── drone/
│   ├── vehicle/
│   └── main.py
├── experiment_logging/     # Logging utilities and helpers
├── external/               # External or vendored code
├── reference/              # Reference materials
├── resource/               # ROS2 resource files
├── scenario/               # Scenario definitions (e.g., tracks)
├── simulation/             # Simulation adapters
├── test/                   # Tests
├── util/                   # Shared utilities
├── CMakeLists.txt
├── package.xml
├── requirements.txt
└── setup.py
```
Primary entry points:
- `experiment/main.py` for running experiments via Hydra
- `evaluation/` scripts for analysis and plotting
- `cpm_lab_dpc_core/` for ROS2 integration
--- 
## Hydra Configuration

Hydra controls all experiment settings via layered config files.

- Main config: `experiment/config/config.yaml`
- Defaults: define which sub-configs load and where they are mounted.
- Example: Parameters in `experiment/config/controller/default_drone_dpc_controller.yaml` appear under `controller`.

You can re-run past configurations by pointing Hydra to a previous run’s `.hydra` folder:
```bash
python -m experiment.main --config-dir outputs/single/2025-12-05_11-02-06_/.hydra --config-name overwrite
```
Note: Rename the run’s `config.yaml` to `overwrite.yaml` (or any name you plan to use with `--config-name`).

**Important**: Configs are applied top-to-bottom. Later-loaded configs (e.g., via `+experiment=name`) override earlier parameters.

### Loading values

When loading the configuration:
- The top-level configuration is a standard `dict`.
- Nested sections are `DictConfig` objects (from OmegaConf).

#### Recommended ways to retrieve values

1. Error if missing (preferred for required values)
   - Dot access (compact):  
     `config.key`
   - Key access (useful in scripts):  
     `config['key']`

2. Provide a default (for optional values)  
   `config.get('key', default_value)`

#### Notes

- The configuration is a Hydra/OmegaConf object, similar to a normal dictionary.
- Some functions may require a plain `dict`. Convert with:
  ```python
  from omegaconf import OmegaConf
  plain_dict = OmegaConf.to_container(cfg)
  ```

### Overrides
Hydra supports fine-grained overrides. Overrides are encoded in the output directory name for reproducibility (e.g., `yyyy-mm-dd-HH-MM-SS_parameter=value`).

- Add (introduce) a parameter:
  ```
  python -m experiment.main +parameter.subparameter=value
  python -m experiment.main +parameter_collection=override_file
  ```
- Replace (override) a parameter:
  ```
  python -m experiment.main parameter.subparameter=value
  python -m experiment.main parameter_collection=override_file
  ```
  
### Multirun (Sweeps)

Launch sweeps to evaluate multiple settings:
```
python -m experiment.main --multirun +hydra=sweep_config
```
Recommendations:
- Use a dedicated sweep file: `+hydra=sweep_file` for:
  - Consistent post-processing and visualization
  - Reproducibility
- Sweep 1–2 parameters at a time for easier visualization.

---

## Outputs

### .hydra
Contains the full YAML configuration used for a run. This ensures the run is always traceable and reproducible.

### Logging
Extensive logging keeps the console focused and preserves detailed traces:
- Configured via `util/config_logger.py` and `logger` in Hydra
- Topics are defined under `logger.topics`; create with:
  ```python
  log = logging.getLogger("desired_topic")
  ```
- A `levels` folder aggregates high-severity logs for rapid triage; a clean run should have none.
- `main.log` in the run’s parent folder contains a full log of all events.

### Plots and Debug
- Controlled via Hydra settings
- Saved in run subfolders
- Enable only what you need to keep runs clear and efficient

### Stats

Structured run statistics are captured via the custom `DataLogger`. These stats are summarized (min, max, mean, spread) and used during post-processing.

- Register stats keys before logging values:
  ```python
  self.data_logger.add_tracked_stats(["new_stats_key"])
  ```
  If a key isn’t registered, it won’t be saved—this safeguards against typos and name mismatches.

- Log values during the run:
  ```python
  self.data_logger.stats_log({"new_stats_key": value})
  ```

- Summary metrics produced per key:
  - `min`: Minimum observed value
  - `max`: Maximum observed value
  - `mean`: Average value
  - `spread`: `max - min`

- Typical usage pattern:
  ```python
  # 1) Register once (e.g., in setup)
  self.data_logger.add_tracked_stats(["tracking_error", "control_effort"])

  # 2) Log on each step or event
  self.data_logger.stats_log({
      "tracking_error": current_error,
      "control_effort": np.linalg.norm(u),
  })
  ```

- Downstream consumption:
  - These summaries are saved with the run artifacts
  - Post-processing scripts read the stats to aggregate results across runs/sweeps

---
## Preprocessing

### Loading and Saving
To accelerate large multiruns, preprocessed data is cached in `.npy` format.
- The system compares the saved `controller.preprocess` against the current configuration to determine compatibility.
- `preprocess_options` are ignored for compatibility checks.

Modes:
1. Default: scan the `data` folder and load the most recent compatible dataset
2. Manual (recommended): specify a target data folder in the config

### Visualization
Preprocessing also generates comparison plots saved in a similarly named folder. These are created once per preprocessing step.

---

## Evaluation

Example usage:

- 2D sweep heatmap:
  ```
  python evaluation/sweep_2d_heatmap.py --n-before 0 --metric drone0.[LOG-TRAC].tracking.abs_tracking_error
  ```

- Batched 2D sweep heatmap:
  ```
  python evaluation/sweep_2d_heatmap_batch.py --all -- --metric drone0.[LOG-TRAC].abs_tracking_error
  ```

## Scenarios
Scenario definitions for vehicle experiments (e.g., race tracks).

---

## Dependencies

Notable:
- `f1tenth_gym` (installed via pip from GitHub)
- `dtaidistance` (DTW-based trajectory comparison)

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## License

Licensed under the MIT License. See [LICENSE](./LICENSE) for details.
