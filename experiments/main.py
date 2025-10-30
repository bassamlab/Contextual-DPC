import importlib
import hydra
from omegaconf import DictConfig, OmegaConf
from experiments.drone_new import AVAILABLE_EXPERIMENTS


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

    # instantiate and run
    try:
        experiment = experiment_cls(cfg)
    except TypeError:
        # some experiments might not accept cfg in constructor; try no-arg then set cfg if possible
        experiment = experiment_cls()
        if hasattr(experiment, "cfg"):
            experiment.cfg = cfg

    if hasattr(experiment, "run") and callable(experiment.run):
        experiment.run()
    else:
        raise RuntimeError(f"Selected experiment '{chosen}' has no runnable .run() method.")


if __name__ == "__main__":
    main()