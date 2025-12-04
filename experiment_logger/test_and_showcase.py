import argparse
import time
from logger import ExperimentLogger


def run_experiment(logger_adapter):
    # Simulate various steps
    logger_adapter.info("Initializing model...", topic="train", extra={})
    time.sleep(0.05)
    logger_adapter.debug("Model config: layers=4, hidden=256", topic="train", extra={})

    logger_adapter.info("Starting training epoch 1/10", topic="train", extra={})
    time.sleep(0.05)
    logger_adapter.warning("Learning rate slightly high, consider tuning", topic="train", extra={})

    # Eval phase
    logger_adapter.info("Running validation...", topic="eval", extra={})
    time.sleep(0.05)
    logger_adapter.error("Validation metric missing 'f1' due to data issue", topic="eval", extra={})

    # Metrics topic
    logger_adapter.info("accuracy=0.83 f1=0.78", topic="metrics", extra={})
    logger_adapter.debug("confusion_matrix=[[12,3],[2,9]]", topic="metrics", extra={})

    # Uncomment to see topic enforcement in action:
    # logger_adapter.info("This should fail", topic="unknown_topic", extra={})


def main():
    parser = argparse.ArgumentParser(description="Experiment logger example")
    parser.add_argument("--log-root", type=str, default="logs", help="Root directory for logs")
    parser.add_argument(
        "--console-level",
        type=str,
        default="INFO",
        help="Console log level (CRITICAL, ERROR, WARNING, INFO, DEBUG, NOTSET)"
    )
    parser.add_argument(
        "--topics",
        type=str,
        default="train,eval,metrics",
        help="Comma-separated list of topics"
    )
    parser.add_argument(
        "--separate-errors",
        action="store_true",
        help="If set, write ERROR messages to levels/ERROR.log (exactly ERROR)"
    )
    parser.add_argument(
        "--separate-critical",
        action="store_true",
        help="If set, write CRITICAL messages to levels/CRITICAL.log (exactly CRITICAL)"
    )
    parser.add_argument(
        "--separate-warnings",
        action="store_true",
        help="If set, write WARNING and above messages to levels/WARNING.log"
    )
    args = parser.parse_args()

    topics = [t.strip() for t in args.topics.split(",") if t.strip()]

    separate_level_logs = {}
    if args.separate_errors:
        separate_level_logs["ERROR"] = {"exact": True}
    if args.separate_critical:
        separate_level_logs["CRITICAL"] = {"exact": True}
    if args.separate_warnings:
        separate_level_logs["WARNING"] = {"exact": False}

    exp_logger = ExperimentLogger(
        root_dir=args.log_root,
        topics=topics,
        separate_level_logs=separate_level_logs or None,
    )

    console_level = ExperimentLogger.parse_level(args.console_level)
    adapter = exp_logger.get_adapter(console_level=console_level)

    try:
        run_experiment(adapter)
    except Exception as e:
        # Show how errors surface when topics are wrong or missing
        adapter.error(f"Experiment failed: {e}", topic=topics[0], extra={})
    finally:
        exp_logger.shutdown()

    print('testing null adapter')
    try:
        run_experiment(ExperimentLogger().get_adapter())
    except Exception as e:
        # Show how errors surface when topics are wrong or missing
        adapter.error(f"Experiment failed: {e}", topic=topics[0], extra={})
    finally:
        exp_logger.shutdown()

    print('testing crash during log')
    try:
        exp_logger = ExperimentLogger(
            root_dir='crash',
            topics=topics,
            separate_level_logs=separate_level_logs or None,
        )
        logger_adapter = exp_logger.get_adapter()
        logger_adapter.info("Initializing model...", topic="train", extra={})
        time.sleep(0.05)
        logger_adapter.debug("Model config: layers=4, hidden=256", topic="train", extra={})
        raise()
    except Exception as e:
        # Show how errors surface when topics are wrong or missing
        adapter.error(f"Experiment failed: {e}", topic=topics[0], extra={})
    finally:
        pass

if __name__ == "__main__":
    main()