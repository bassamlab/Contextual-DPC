import logging
from pathlib import Path
from typing import Dict, Iterable, Optional, Union


LOG_LEVELS_MAP = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}

class _NoOpAdapter:
    """
    A no-op adapter that matches the interface used by ExperimentLogger adapters.
    It accepts any arguments and does nothing, preventing errors when logging is disabled.
    """

    def info(self, *args, **kwargs): pass
    def debug(self, *args, **kwargs): pass
    def warning(self, *args, **kwargs): pass
    def error(self, *args, **kwargs): pass
    def critical(self, *args, **kwargs): pass



class UnknownTopicError(ValueError):
    def __init__(self, topic: str, known_topics: Iterable[str]):
        super().__init__(
            f"Unknown topic '{topic}'. Known topics: {', '.join(sorted(known_topics)) or '(none)'}"
        )
        self.topic = topic
        self.known_topics = list(known_topics)


class TopicEnforcingAdapter(logging.LoggerAdapter):
    """
    LoggerAdapter that:
    - Accepts a 'topic' keyword argument (preferred), or 'extra={"topic": ...}' for backward compatibility.
    - Ensures the topic is registered.
    - Injects 'topic' into the LogRecord via extra.
    """

    def __init__(self, logger: logging.Logger, known_topics: Iterable[str]):
        super().__init__(logger, extra={})
        self.known_topics = set(known_topics)

    def process(self, msg, kwargs):
        # Prefer 'topic' kwarg; fall back to extra['topic']
        topic = kwargs.pop("topic", None)
        extra = kwargs.setdefault("extra", {})
        if topic is None:
            topic = extra.get("topic")

        if topic is None:
            raise ValueError("A 'topic' must be provided as a keyword argument or in extra for logging messages.")
        if topic not in self.known_topics:
            raise UnknownTopicError(topic, self.known_topics)

        # Ensure the record gets 'topic' through extra
        extra["topic"] = topic
        return msg, kwargs

    # Optional: helper to create topic-bound proxies (no need to pass topic each call)
    def for_topic(self, topic: str) -> "TopicBoundAdapter":
        if topic not in self.known_topics:
            raise UnknownTopicError(topic, self.known_topics)
        return TopicBoundAdapter(self.logger, topic)


class TopicBoundAdapter(logging.LoggerAdapter):
    """
    A convenience adapter bound to a single topic.
    Allows calls like: topic_logger.info("message") without passing topic.
    """

    def __init__(self, logger: logging.Logger, topic: str):
        super().__init__(logger, extra={"topic": topic})
        self.topic = topic

    def process(self, msg, kwargs):
        extra = kwargs.setdefault("extra", {})
        extra["topic"] = self.topic
        return msg, kwargs


class TopicFilter(logging.Filter):
    """
    Filters records to only allow those with matching 'topic'.
    """

    def __init__(self, topic: str, name: str = ""):
        super().__init__(name)
        self.topic = topic

    def filter(self, record: logging.LogRecord) -> bool:
        topic = getattr(record, "topic", None)
        return topic == self.topic


class LevelFilter(logging.Filter):
    """
    Filters records to only allow those at or above a specific level.
    If you want exactly one level (e.g., only ERROR), set exact=True.
    """

    def __init__(self, level: int, exact: bool = False, name: str = ""):
        super().__init__(name)
        self.level = level
        self.exact = exact

    def filter(self, record: logging.LogRecord) -> bool:
        if self.exact:
            return record.levelno == self.level
        return record.levelno >= self.level


class ExperimentLogger:
    """
    ExperimentLogger wraps Python's logging to provide:
    - Strict topic registration: messages must specify a known topic.
    - Per-topic flat file logs in the root log dir (no subfolders).
    - Level-specific files in a 'levels' subfolder (e.g., levels/ERROR.log).
    - An aggregate main.log one directory above root_dir containing all messages.
    - Configurable console log level (CLI-friendly).
    - Passable adapter compatible with logging API.
    """

    def __init__(
        self,
        root_dir: Union[str, Path] = None,
        topics: Iterable[str] = None,
        *,
        base_level: int = logging.DEBUG,
        fmt: str = "[%(asctime)s] [%(levelname)s] [%(topic)s] %(message)s",
        datefmt: str = "%Y-%m-%d %H:%M:%S",
        # Configure separate level logs: map of level name -> {"exact": bool}
        separate_level_logs: Optional[Dict[str, Dict[str, Union[bool]]]] = None,
        # Aggregate log settings
        aggregate_log: bool = True,
        aggregate_filename: str = "main.log",
    ):
        """
        Parameters:
            root_dir: directory to store logs
            topics: iterable of topic names (each gets <topic>.log)
            base_level: base logger level
            fmt/datefmt: formatter
            separate_level_logs:
                Example:
                    {
                        "ERROR": {"exact": True},
                        "CRITICAL": {"exact": True},
                        "WARNING": {"exact": False}
                    }
                - exact=True writes only that exact level
                - exact=False writes level and above (e.g., WARNING and higher)
                Files are saved under <root_dir>/levels/<LEVEL>.log
            aggregate_log: when True, write all messages to <root_dir>/../main.log
            aggregate_filename: name of the aggregate log file
        """
        # Disabled mode when constructed without configuration (Null Object pattern)
        self._disabled = root_dir is None and topics is None and separate_level_logs is None

        if self._disabled:
            # One-time warning to alert the user that logging is disabled
            print("[WARNING] Dummy ExperimentLogger is in use: no logs will be persisted.")
            self.topics = []
            self.root_dir = None
            self.separate_level_logs = None
            self.get_adapter = lambda: _NoOpAdapter()
            return

        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

        self.topics = sorted(set(topics))
        if not self.topics:
            raise ValueError("You must provide at least one topic.")

        self._logger = logging.getLogger(f"ExperimentLogger:{self.root_dir}")
        self._logger.setLevel(base_level)
        self._logger.propagate = False  # Avoid double logging to root logger

        # Clear any existing handlers to avoid duplicates
        self._logger.handlers.clear()

        self._formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
        self._topic_handlers: Dict[str, logging.Handler] = {}
        self._level_handlers: Dict[str, logging.Handler] = {}
        self._aggregate_handler: Optional[logging.Handler] = None

        # Create per-topic file handlers as flat files in root_dir
        for topic in self.topics:
            file_path = self.root_dir / f"{topic}.log"
            handler = logging.FileHandler(file_path, mode="a", encoding="utf-8", delay=False)
            handler.setLevel(logging.DEBUG)  # Capture everything to file per topic
            handler.setFormatter(self._formatter)
            handler.addFilter(TopicFilter(topic))
            self._logger.addHandler(handler)
            self._topic_handlers[topic] = handler

        # Configure separate level logs (under levels subfolder) if requested
        if separate_level_logs:
            levels_dir = self.root_dir / "levels"
            # Defensive: ensure directory creation and check it exists
            try:
                levels_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                raise RuntimeError(f"Failed to create levels directory at '{levels_dir}': {e}")

            if not levels_dir.exists() or not levels_dir.is_dir():
                raise RuntimeError(f"Levels directory '{levels_dir}' was not created successfully.")

            for level_name, cfg in separate_level_logs.items():
                level_key = level_name.upper().strip()
                level_int = self.parse_level(level_key)
                exact = bool(cfg.get("exact", True))  # default to exact
                file_path = levels_dir / f"{level_key}.log"

                handler = logging.FileHandler(file_path, mode="a", encoding="utf-8", delay=False)
                handler.setLevel(logging.DEBUG)  # accept all; filter decides
                handler.setFormatter(self._formatter)
                handler.addFilter(LevelFilter(level_int, exact=exact))

                self._logger.addHandler(handler)
                self._level_handlers[level_key] = handler

        # Aggregate log handler writing to the parent of root_dir
        if aggregate_log:
            parent_dir = self.root_dir.parent
            try:
                parent_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                # Parent should usually exist; continue if creation fails
                pass
            aggregate_path = parent_dir / aggregate_filename
            agg = logging.FileHandler(aggregate_path, mode="a", encoding="utf-8", delay=False)
            agg.setLevel(logging.DEBUG)  # Capture all messages
            agg.setFormatter(self._formatter)
            # No filters: we want everything that reaches this logger
            self._logger.addHandler(agg)
            self._aggregate_handler = agg

        # Console handler is optional and can have a different level; constructed on demand
        self._console_handler: Optional[logging.Handler] = None

    def get_adapter(self, console_level: Optional[int] = None) -> logging.LoggerAdapter:
        """
        Returns a TopicEnforcingAdapter that you can pass throughout your code.
        Optionally sets up a console handler at the given level.

        console_level:
            - None: no console output handler is added
            - int (e.g., logging.INFO): adds a StreamHandler with the given level
        """
        if console_level is not None:
            if self._console_handler is not None:
                self._console_handler.setLevel(console_level)
            else:
                ch = logging.StreamHandler()
                ch.setLevel(console_level)
                ch.setFormatter(self._formatter)
                self._logger.addHandler(ch)
                self._console_handler = ch

        return TopicEnforcingAdapter(self._logger, self.topics)

    def add_topics(self, new_topics: Iterable[str]) -> None:
        """
        Dynamically add new topics at runtime. Creates flat files in root_dir.
        """
        for topic in new_topics:
            if topic in self.topics:
                continue
            file_path = self.root_dir / f"{topic}.log"
            handler = logging.FileHandler(file_path, mode="a", encoding="utf-8", delay=False)
            handler.setLevel(logging.DEBUG)
            handler.setFormatter(self._formatter)
            handler.addFilter(TopicFilter(topic))
            self._logger.addHandler(handler)
            self._topic_handlers[topic] = handler
            self.topics.append(topic)

    def remove_topic(self, topic: str) -> None:
        """
        Remove a topic and its handler. Does not delete files on disk.
        """
        if topic not in self.topics:
            return
        handler = self._topic_handlers.pop(topic, None)
        if handler:
            try:
                self._logger.removeHandler(handler)
                handler.close()
            except Exception:
                pass
        self.topics = [t for t in self.topics if t != topic]

    def shutdown(self) -> None:
        """
        Cleanly close all handlers. Useful at program end or before reconfiguring.
        """
        handlers = list(self._logger.handlers)
        for h in handlers:
            try:
                self._logger.removeHandler(h)
                h.close()
            except Exception:
                pass

    @staticmethod
    def parse_level(level_name_or_int: Union[str, int]) -> int:
        """
        Convenience: parse level from string (e.g., 'INFO') or int.
        """
        if isinstance(level_name_or_int, int):
            return level_name_or_int
        key = str(level_name_or_int).upper().strip()
        if key not in LOG_LEVELS_MAP:
            raise ValueError(
                f"Unknown log level '{level_name_or_int}'. "
                f"Choose from {', '.join(LOG_LEVELS_MAP.keys())} or use an int."
            )
        return LOG_LEVELS_MAP[key]