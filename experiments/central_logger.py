"""
Centralized logging manager for Hydra experiments.

API:
    setup_logging(cfg_logging: dict, run_meta: dict, output_folder: str)
    get_logger(name: Optional[str]) -> logging.Logger
    get_adapter(name: str, extra: Optional[dict]) -> logging.LoggerAdapter
    stop_logging()

Design:
- Single run file in output_folder (RotatingFileHandler, level=NOTSET so it records everything).
- Optional structured JSON output. Run metadata is injected into every LogRecord via RunMetaFilter.
- Optional multiprocessing.QueueHandler + QueueListener for process-safe centralization.
"""
import logging
import logging.handlers
import multiprocessing
import os
import sys
import json
from typing import Optional, Dict, Any, Iterable

_QUEUE: Optional[multiprocessing.Queue] = None
_LISTENER: Optional[logging.handlers.QueueListener] = None
_RUN_META: Dict[str, Any] = {}

# ----------------- Filters & Formatters -----------------


class RunMetaFilter(logging.Filter):
    def __init__(self, run_meta: Dict[str, Any]):
        super().__init__()
        self.run_meta = run_meta or {}

    def filter(self, record: logging.LogRecord) -> bool:
        # Inject run_meta into the record as attributes if they don't already exist
        for k, v in self.run_meta.items():
            if not hasattr(record, k):
                try:
                    json.dumps({k: v})
                    setattr(record, k, v)
                except Exception:
                    setattr(record, k, repr(v))
        return True


class JsonRunFormatter(logging.Formatter):
    """
    JSON formatter that:
      - produces an ISO-like timestamp with microseconds (works on Windows)
      - safely serializes extra LogRecord attributes (fall back to str() when needed)
      - always returns a string and never raises during formatting
    """
    def _safe_serialize(self, value):
        """
        Try to make `value` JSON serializable:
        - If it's already serializable, return it.
        - If json.dumps fails, try common conversions (numpy arrays / scalars).
        - Otherwise return str(value) as fallback.
        """
        try:
            # Quick test: many primitives and containers pass this
            json.dumps(value)
            return value
        except Exception:
            pass

        # numpy conversion support
        try:
            import numpy as _np
            if isinstance(value, _np.ndarray):
                return value.tolist()
            if isinstance(value, _np.generic):
                # np.asscalar is deprecated; convert via item()
                return value.item()
        except Exception:
            pass

        # For sparse matrices etc. try to convert to list or repr
        try:
            # Some objects provide a tolist() method (e.g., numpy, some arrays)
            if hasattr(value, "tolist") and callable(getattr(value, "tolist")):
                try:
                    return value.tolist()
                except Exception:
                    pass
        except Exception:
            pass

        # Final fallback
        try:
            return str(value)
        except Exception:
            try:
                return repr(value)
            except Exception:
                return "<unserializable>"

    def _format_time_iso(self, record):
        """
        Return an ISO-like timestamp with microseconds, e.g. 2025-10-16T15:34:09.123456Z.
        Use datetime.fromtimestamp(record.created) instead of time.strftime to support %f on all platforms.
        """
        try:
            from datetime import datetime, timezone
            dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
            # Use Z to indicate UTC (consistent with earlier approach)
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        except Exception:
            # Fallback: use the base formatter behavior without %f
            try:
                return super().formatTime(record)
            except Exception:
                # Last resort: numeric timestamp
                return str(record.created)

    def formatTime(self, record, datefmt=None):
        # If caller provided a datefmt, try to use it but avoid passing unsupported %f into time.strftime.
        if datefmt:
            # If datefmt contains %f, use the iso helper which supports microseconds.
            if "%f" in datefmt:
                return self._format_time_iso(record)
            try:
                return super().formatTime(record, datefmt=datefmt)
            except Exception:
                return self._format_time_iso(record)
        # Default behavior: return ISO-like with microseconds (safe)
        return self._format_time_iso(record)

    def format(self, record: logging.LogRecord) -> str:
        # Build structured payload
        try:
            ts = self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S.%fZ")
        except Exception:
            # if anything goes wrong, fall back to safer time formatting
            ts = self.formatTime(record)

        payload = {
            "timestamp": ts,
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "lineno": record.lineno,
            "func": record.funcName,
            "message": record.getMessage(),
        }

        # exc_info -> string if present
        if record.exc_info:
            try:
                payload["exc_info"] = self.formatException(record.exc_info)
            except Exception:
                payload["exc_info"] = str(record.exc_info)

        # Standard attributes we don't want to copy into extras
        standard = {
            "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
            "created", "msecs", "relativeCreated", "thread", "threadName",
            "processName", "process", "message",
        }

        # Safely include non-standard attributes from the LogRecord
        try:
            for k, v in record.__dict__.items():
                if k in standard:
                    continue
                if k in payload:
                    continue
                payload[k] = self._safe_serialize(v)
        except Exception:
            # If anything goes wrong here, don't let it break logging
            payload["__extras_error__"] = "failed_to_serialize_record_items"

        # Attach global run metadata in safe, serializable form
        try:
            global _RUN_META
            if _RUN_META:
                safe_meta = {}
                for mk, mv in _RUN_META.items():
                    safe_meta[mk] = self._safe_serialize(mv)
                payload.setdefault("run_meta", safe_meta)
        except Exception:
            try:
                payload.setdefault("run_meta", "<unserializable_run_meta>")
            except Exception:
                pass

        # Final JSON encode of payload. If this fails, fall back to a simple textual line.
        try:
            return json.dumps(payload, ensure_ascii=False)
        except Exception:
            try:
                return f"{payload.get('timestamp','')} {payload.get('level','')} {payload.get('logger','')}: {payload.get('message','')}"
            except Exception:
                return f"{record.levelname} {record.name}: {record.getMessage()}"

class ModulePrefixFilter(logging.Filter):
    """
    Allow only records whose logger name starts with one of the supplied prefixes.
    Useful for a debug-only file that should receive detailed logs from only some modules.
    """
    def __init__(self, prefixes: Iterable[str]):
        super().__init__()
        self.prefixes = tuple(prefixes) if prefixes else tuple()

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.prefixes:
            return False
        name = record.name or ""
        return any(name == p or name.startswith(p + ".") for p in self.prefixes)


# ----------------- Handler factories -----------------


def _make_file_handler(path: str, max_bytes: int = 10 * 1024 * 1024, backup_count: int = 5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = logging.handlers.RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    fh.setLevel(logging.NOTSET)
    return fh


def _make_console_handler(level: int, fmt: str = "%(asctime)s %(levelname)s %(name)s: %(message)s"):
    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter(fmt))
    return ch


# ----------------- Public API -----------------


def setup_logging(cfg_logging: Optional[Dict[str, Any]], run_meta: Dict[str, Any], output_folder: str):
    """
    cfg_logging supports:
      - structured: bool
      - use_queue: bool
      - queue_size: int
      - console: {enabled, level, format}
      - file: {enabled, filename, structured, max_bytes, backup_count}
      - debug_file: {enabled, filename, max_bytes, backup_count}
      - debug_modules: [ "controllers", "controllers.drone", ... ]  # prefixes to capture into debug file
      - override_levels: { "matplotlib.font_manager": "WARNING", "urllib3": "WARNING" }
    """
    global _QUEUE, _LISTENER, _RUN_META
    _RUN_META = dict(run_meta or {})

    cfg = cfg_logging or {}
    root = logging.getLogger()

    # Remove existing handlers
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.DEBUG)
    logging.captureWarnings(True)
    root.addFilter(RunMetaFilter(_RUN_META))

    handlers = []

    # Main run file (captures everything)
    file_cfg = cfg.get("file", {})
    if file_cfg.get("enabled", True):
        filename = file_cfg.get("filename", "experiment.log")
        path = os.path.join(output_folder, filename)
        fh = _make_file_handler(path, max_bytes=int(file_cfg.get("max_bytes", 10 * 1024 * 1024)),
                                backup_count=int(file_cfg.get("backup_count", 5)))
        structured_file = bool(file_cfg.get("structured", cfg.get("structured", True)))
        if structured_file:
            fh.setFormatter(JsonRunFormatter())
        else:
            fh.setFormatter(logging.Formatter(file_cfg.get("format", "%(asctime)s %(levelname)s %(name)s: %(message)s")))
        handlers.append(fh)

    # Optional debug file that only stores DEBUG from selected module prefixes
    debug_cfg = cfg.get("debug_file", {})
    debug_modules = cfg.get("debug_modules", []) or debug_cfg.get("modules", [])
    if debug_cfg.get("enabled", False) and debug_modules:
        dbg_filename = debug_cfg.get("filename", "debug.log")
        dbg_path = os.path.join(output_folder, dbg_filename)
        dbg_fh = _make_file_handler(dbg_path, max_bytes=int(debug_cfg.get("max_bytes", 10 * 1024 * 1024)),
                                   backup_count=int(debug_cfg.get("backup_count", 3)))
        # debug file should capture DEBUG messages (or more)
        dbg_fh.setLevel(logging.DEBUG)
        # keep structured for debug file as well if requested
        if debug_cfg.get("structured", True):
            dbg_fh.setFormatter(JsonRunFormatter())
        else:
            dbg_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(module)s:%(lineno)d] %(message)s"))
        dbg_fh.addFilter(ModulePrefixFilter(debug_modules))
        handlers.append(dbg_fh)

    # Console handler
    console_cfg = cfg.get("console", {})
    if console_cfg.get("enabled", True):
        level_name = str(console_cfg.get("level", cfg.get("level", "INFO"))).upper()
        console_level = getattr(logging, level_name, logging.INFO)
        ch = _make_console_handler(console_level, console_cfg.get("format"))
        handlers.append(ch)

    use_queue = bool(cfg.get("use_queue", False))
    if use_queue:
        queue_size = int(cfg.get("queue_size", 0) or 0)
        _QUEUE = multiprocessing.Queue(maxsize=queue_size if queue_size > 0 else 0)
        qh = logging.handlers.QueueHandler(_QUEUE)
        root.addHandler(qh)
        _LISTENER = logging.handlers.QueueListener(_QUEUE, *handlers, respect_handler_level=False)
        _LISTENER.start()
    else:
        for h in handlers:
            root.addHandler(h)

    # Apply per-logger override levels (useful to silence noisy libs)
    for name, lvl in cfg.get("override_levels", {}).items():
        try:
            logging.getLogger(name).setLevel(getattr(logging, str(lvl).upper()))
        except Exception:
            # ignore invalid level strings
            pass


def get_logger(name: Optional[str] = None) -> logging.Logger:
    return logging.getLogger(name) if name else logging.getLogger()


def get_adapter(name: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> logging.LoggerAdapter:
    """
    Return a LoggerAdapter that merges the global run_meta fields and any caller-provided extra fields
    into every LogRecord. This is convenient for experiment code that wants run metadata in structured logs.
    """
    logger = get_logger(name)
    combined = dict(_RUN_META or {})
    if extra:
        # merge caller extra (caller values override _RUN_META if keys collide)
        combined.update(extra)
    return logging.LoggerAdapter(logger, combined)


def stop_logging():
    global _LISTENER, _QUEUE
    if _LISTENER is not None:
        try:
            _LISTENER.stop()
        except Exception:
            pass
        _LISTENER = None
    if _QUEUE is not None:
        try:
            _QUEUE.close()
        except Exception:
            pass
        _QUEUE = None

    root = logging.getLogger()
    for handler in list(root.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
    root.handlers = []