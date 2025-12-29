from copy import copy
from typing import Dict, Any

from omegaconf import OmegaConf, DictConfig

def load_controller_options(controller_cfg: Dict[str, Any]):
    """"
    Loads manditory controller configurations ands adds them to the full preprocess config
    """
    manditory_controller_cfgs = getattr(controller_cfg.preprocess, "controller_configs", {})

    # Ensuring proper change to normal dictionary
    if type(controller_cfg) is DictConfig:
        full_preprocess_config = OmegaConf.to_container(copy(controller_cfg.preprocess), resolve=True, enum_to_str=True)
    else:
        full_preprocess_config = dict(copy(controller_cfg.preprocess))

    controller_config = {}
    for config in manditory_controller_cfgs:
        controller_config[config] = getattr(controller_cfg, config, None)
    full_preprocess_config['controller'] = controller_config
    return full_preprocess_config