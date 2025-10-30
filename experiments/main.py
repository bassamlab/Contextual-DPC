import sys
import importlib
import hydra
from omegaconf import DictConfig, OmegaConf
from experiments.drone_new import AVAILABLE_EXPERIMENTS


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Loads configuration (merging dataclass, YAML, CLI), selects and starts experiment.
    Selection behavior:
      - If cfg.experiment.mode == "interactive" (or cfg.experiment.name == "console"):
          show an interactive numbered menu to select an experiment.
      - Otherwise, use cfg.experiment.name to pick the experiment class by name.
    The selected class will be instantiated with the full cfg and its .run() method will be called.
    """
    # normalize config access
    cfg_exp = {}
    if "experiment" in cfg:
        cfg_exp = OmegaConf.to_container(cfg.experiment, resolve=True) or {}

    mode = cfg_exp.get("mode", "config")
    name = cfg_exp.get("name", None)

    # If user asks for interactive selection or name explicitly set to "console"
    if mode == "interactive" or (isinstance(name, str) and name.lower() == "console"):
        names = sorted(AVAILABLE_EXPERIMENTS.keys())
        print("Select an experiment to run:")
        for i, n in enumerate(names, start=1):
            print(f"  {i}. {n}")
        try:
            choice = input("Enter number or name: ").strip()
        except EOFError:
            print("No interactive input available (EOF). Exiting.")
            sys.exit(1)

        # accept number or name
        sel_name = None
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(names):
                sel_name = names[idx]
        else:
            # accept exact name or case-insensitive match
            if choice in AVAILABLE_EXPERIMENTS:
                sel_name = choice
            else:
                # try case-insensitive match
                for n in names:
                    if n.lower() == choice.lower():
                        sel_name = n
                        break

        if sel_name is None:
            print("Invalid selection. Exiting.")
            sys.exit(1)
        chosen = sel_name
    else:
        if not name:
            raise RuntimeError(
                "No experiment selected. Set cfg.experiment.name in config or use mode: interactive."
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