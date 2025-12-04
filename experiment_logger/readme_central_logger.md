# Experiment Logger

A simple, extensible experiment logger built on Python's standard `logging` module with:

- Passable logger object (`logging.LoggerAdapter`) that enforces per-message topics
- Strict topic registration (unknown topics raise a helpful error)
- Flat per-topic log files in a single directory (no subfolders)
- Level-specific log files under a `levels/` subfolder (e.g., `levels/ERROR.log`, `levels/CRITICAL.log`)
- CLI-configurable console log level
- Minimal API with rich features inherited from `logging`
- Dummy logger with warning when `run_experiment(ExperimentLogger().get_adapter())` is created

## Installation

This project uses only the Python standard library. Place `experiment_logger.py` in your project and import it.

## Quick Start

```bash
python example_usage.py --log-root ./experiment_logs --console-level INFO --topics train,eval,metrics --separate-errors --separate-critical
```

Directory structure created:

```
experiment_logs/
├── train.log
├── eval.log
├── metrics.log
└── levels/
    ├── ERROR.log
    └── CRITICAL.log
```

Console output respects `--console-level`, while each topic's file logs receive all levels (DEBUG and above). Level-specific files collect the configured levels (exact or threshold).

## Programmatic Usage

```python
from experiment_logger import ExperimentLogger

separate = {
    "ERROR": {"exact": True},
    "CRITICAL": {"exact": True},
    # WARNING and above in one file:
    "WARNING": {"exact": False},
}

exp_logger = ExperimentLogger(root_dir="logs", topics=["train", "eval", "metrics"], separate_level_logs=separate)
adapter = exp_logger.get_adapter(console_level=ExperimentLogger.parse_level("INFO"))

# Pass adapter to deeper functions
def train_step(logger):
    logger.debug("Batch=42 loss=0.35", topic="train", extra={})

train_step(adapter)

# Topic-enforced logging
adapter.info("Validation started", topic="eval", extra={})
adapter.error("Data missing", topic="eval", extra={})  # also appears in levels/ERROR.log
adapter.critical("Catastrophic failure", topic="train", extra={})  # also appears in levels/CRITICAL.log

# Optional per-topic proxy to avoid passing 'topic' each time:
train_logger = adapter.for_topic("train")
train_logger.info("Started loop", extra={})  # topic injected automatically
train_logger.debug("Step=17 lr=1e-3", extra={})
```

## API Notes

- Topic argument:
  - Preferred: pass `topic="..."` as a keyword argument to log calls.
  - Backward-compatible: `extra={"topic": "..."}` also works.
  - Missing or unknown topics raise helpful errors.

- Level-specific logs:
  - Configure with `separate_level_logs={"ERROR": {"exact": True}, "CRITICAL": {"exact": True}, "WARNING": {"exact": False}}`
  - Files are created under `levels/<LEVEL>.log`.

- All other APIs remain the same as before.