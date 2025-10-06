import hydra
from hydra.core.config_store import ConfigStore
from experiments.base_experiment import DroneExperimentConfig, BaseDroneExperiment
from experiments.drone_new import ClosedLoopControl, ClosedLoopPrediction, CollectPEData

from dataclasses import dataclass

@dataclass
class ExpConfig(DroneExperimentConfig):
    "Class overiding the DroneExperimentConfig dataclass to add a verbose flag."
    verbose: bool = True

# Register the config with Hydra's ConfigStore for structured config usage.
cs = ConfigStore.instance()
cs.store(name="drone_experiment_config", node=ExpConfig)

@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: ExpConfig) -> None:
    """
    Loads configuration (merging dataclass, YAML, CLI), starts experiment.
    """
    print(f"Type of cfg: {type(cfg)}")
    experiment = CollectPEData(cfg)
    experiment.run()

if __name__ == "__main__":
    main()