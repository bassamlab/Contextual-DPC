import hydra
from experiments.base_experiment import BaseDroneExperiment
from experiments.drone_new import *
from omegaconf import DictConfig


#todo make the script command line configurable for which experiment I want to run
@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Loads configuration (merging dataclass, YAML, CLI), starts experiment.
    """
    #experiment = ClosedLoopPrediction(cfg)
    #experiment.run()

    DeePCprediction(cfg)

if __name__ == "__main__":
    main()