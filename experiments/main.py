import hydra
from base_experiment import DroneExperimentConfig, BaseDroneExperiment


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DroneExperimentConfig) -> None:
    """
    Loads configuration (merging dataclass, YAML, CLI), starts experiment.
    """
    experiment = BaseDroneExperiment(cfg)
    experiment.run()
