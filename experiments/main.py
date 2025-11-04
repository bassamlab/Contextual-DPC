import importlib
import inspect
import logging
import gc
import sys
import os

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.drone_new import AVAILABLE_EXPERIMENTS
from experiments.central_logger import stop_logging


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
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
        experiments_mod = importlib.import_module("experiments")
        experiment_cls = getattr(experiments_mod, chosen)

    # Instantiate experiment using constructor inspection
    sig = inspect.signature(experiment_cls)
    params = sig.parameters

    if len(params) == 0:
        experiment = experiment_cls()
        if hasattr(experiment, "cfg"):
            experiment.cfg = cfg
    else:
        experiment = experiment_cls(cfg)

    # Run experiment
    if not (hasattr(experiment, "run") and callable(experiment.run)):
        raise RuntimeError(f"Selected experiment '{chosen}' has no runnable .run() method.")
    experiment.run()

    # Cleanup (no exception swallowing)
    if hasattr(experiment, "end_experiment"):
        experiment.end_experiment()

    if hasattr(experiment, "data_logger") and getattr(experiment, "data_logger") is not None:
        if hasattr(experiment.data_logger, "close"):
            experiment.data_logger.close()

    stop_logging()

    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()

    del experiment
    gc.collect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()