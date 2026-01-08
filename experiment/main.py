import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import get_class

@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if "_target_" not in cfg.experiment:
        raise RuntimeError("cfg.experiment is missing _target_")

    exp_cls = get_class(cfg.experiment._target_)
    exp = exp_cls(cfg)          # <-- your existing constructor style
    exp.run()

if __name__ == "__main__":
    main()