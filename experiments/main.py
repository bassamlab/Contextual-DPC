# (updated) Launcher that preloads data (when possible) and passes it into the experiment constructor.

import importlib
import hydra
from omegaconf import DictConfig, OmegaConf
from experiments.drone_new import AVAILABLE_EXPERIMENTS

# new imports for preloading
from hydra.core.hydra_config import HydraConfig
from controllers.data_processing import read_data
import os


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Loads configuration (merging dataclass, YAML, CLI), selects and starts experiment.

    Interactive selection has been removed. The experiment must be selected by name
    via cfg.experiment.name (from the config file or CLI override).
    """
    # normalize config access
    cfg_exp = {}
    if "experiment" in cfg:
        cfg_exp = OmegaConf.to_container(cfg.experiment, resolve=True) or {}

    mode = cfg_exp.get("mode", "config")
    name = cfg_exp.get("name", None)

    if not name:
        raise RuntimeError(
            "No experiment selected. Set cfg.experiment.name in config (interactive mode is disabled)."
        )
    chosen = name

    # get class from mapping
    experiment_cls = AVAILABLE_EXPERIMENTS.get(chosen)
    if experiment_cls is None:
        # last-resort: try importing by name from experiments module
        try:
            experiments_mod = importlib.import_module("experiments")
            experiment_cls = getattr(experiments_mod, chosen)
        except Exception:
            available = ", ".join(sorted(AVAILABLE_EXPERIMENTS.keys()))
            raise RuntimeError(
                f"Experiment '{chosen}' not found. Available: {available}"
            )

    # Try to preload dataset once if Hydra's runtime indicates MULTIRUN.
    preloaded_data = None
    try:
        hydra_cfg = HydraConfig.get()
        if hydra_cfg.mode.name == "MULTIRUN":
            # Attempt to find latest file in data/drone and read it once.
            data_dir = "data/drone"
            if os.path.isdir(data_dir):
                numbers_filenames = [
                    int("".join(filter(str.isdigit, f)))
                    for f in os.listdir(data_dir)
                    if f.startswith("inputs_outputs") and f.endswith(".csv")
                ]
                if numbers_filenames:
                    latest_data_file = os.path.join(data_dir, f"inputs_outputs{max(numbers_filenames)}.csv")
                    # read_data is potentially expensive — do it once and pass into experiment
                    preloaded_data = read_data(latest_data_file)
    except Exception:
        # If HydraConfig isn't available or something fails, just continue with preloaded_data=None
        preloaded_data = None

    # instantiate and run — try to pass preloaded_data into constructor first
    try:
        experiment = experiment_cls(cfg, preloaded_data=preloaded_data)
    except TypeError:
        # some experiments might not accept the extra constructor arg; fall back to previous behavior
        experiment = experiment_cls(cfg)
        if hasattr(experiment, "cfg"):
            experiment.cfg = cfg

    if hasattr(experiment, "run") and callable(experiment.run):
        experiment.run()
    else:
        raise RuntimeError(f"Selected experiment '{chosen}' has no runnable .run() method.")


if __name__ == "__main__":
    main()