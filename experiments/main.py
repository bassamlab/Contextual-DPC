import importlib
import hydra
from omegaconf import DictConfig, OmegaConf
from experiments.drone_new import AVAILABLE_EXPERIMENTS
import gc
from experiments.central_logger import stop_logging  # ensure we can stop logging between runs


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

    # instantiate and run — experiments handle their own data loading now
    experiment = None
    try:
        # Instantiate using the standard constructor signature (cfg only).
        # Some experiments may accept additional args, but we intentionally avoid
        # preloading here so each experiment can control how/when to load its data.
        try:
            experiment = experiment_cls(cfg)
        except TypeError:
            # fallback: try no-arg instantiation as a last resort
            experiment = experiment_cls()
            if hasattr(experiment, "cfg"):
                experiment.cfg = cfg

        if hasattr(experiment, "run") and callable(experiment.run):
            experiment.run()
        else:
            raise RuntimeError(f"Selected experiment '{chosen}' has no runnable .run() method.")
    finally:
        # Aggressive per-run cleanup so in-process multirun doesn't leak memory.
        try:
            # give experiment a chance to close resources
            if experiment is not None and hasattr(experiment, "end_experiment"):
                try:
                    experiment.end_experiment()
                except Exception:
                    pass

            if (experiment is not None and hasattr(experiment, "data_logger") and getattr(experiment,"data_logger") is not None and hasattr(
                    experiment.data_logger, "close")):
                try:
                    experiment.data_logger.close()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            # remove references and force garbage collection
            del experiment
        except Exception:
            pass

        # ensure centralized logging is stopped and handlers removed
        try:
            stop_logging()
        except Exception:
            pass

        # final GC sweep
        try:
            gc.collect()
        except Exception:
            pass


if __name__ == "__main__":
    main()