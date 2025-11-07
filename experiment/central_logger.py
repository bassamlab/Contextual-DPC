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
_RUN_META_FILTER: Optional[logging.Filter] = None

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
    # (unchanged) same implementation as before
    def _safe_serialize(self, value):
        try:
            json.dumps(value)
            return value
        except Exception:
            pass
        try:
            import numpy as _np
            if isinstance(value, _np.ndarray):
                return value.tolist()
            if isinstance(value, _np.generic):
                return value.item()
        except Exception:
            pass
        try:
            if hasattr(value, "tolist") and callable(getattr(value, "tolist")):
                try:
                    return value.tolist()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            return str(value)
        except Exception:
            try:
                return repr(value)
            except Exception:
                return "<unserializable>"

    def _format_time_iso(self, record):
        try:
            from datetime import datetime, timezone
            dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        except Exception:
            try:
                return super().formatTime(record)
            except Exception:
                return str(record.created)

    def formatTime(self, record, datefmt=None):
        if datefmt:
            if "%f" in datefmt:
                return self._format_time_iso(record)
            try:
                return super().formatTime(record, datefmt=datefmt)
            except Exception:
                return self._format_time_iso(record)
        return self._format_time_iso(record)

    def format(self, record: logging.LogRecord) -> str:
        try:
            ts = self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S.%fZ")
        except Exception:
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

        if record.exc_info:
            try:
                payload["exc_info"] = self.formatException(record.exc_info)
            except Exception:
                payload["exc_info"] = str(record.exc_info)

        standard = {
            "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
            "created", "msecs", "relativeCreated", "thread", "threadName",
            "processName", "process", "message",
        }

        try:
            for k, v in record.__dict__.items():
                if k in standard:
                    continue
                if k in payload:
                    continue
                payload[k] = self._safe_serialize(v)
        except Exception:
            payload["__extras_error__"] = "failed_to_serialize_record_items"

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

        try:
            return json.dumps(payload, ensure_ascii=False)
        except Exception:
            try:
                return f"{payload.get('timestamp','')} {payload.get('level','')} {payload.get('logger','')}: {payload.get('message','')}"
            except Exception:
                return f"{record.levelname} {record.name}: {record.getMessage()}"

class ModulePrefixFilter(logging.Filter):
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
    global _QUEUE, _LISTENER, _RUN_META, _RUN_META_FILTER
    _RUN_META = dict(run_meta or {})

    cfg = cfg_logging or {}
    root = logging.getLogger()

    # Remove existing handlers and filters (defensive)
    for h in list(root.handlers):
        try:
            root.removeHandler(h)
            try:
                h.flush()
                h.close()
            except Exception:
                pass
        except Exception:
            pass
    # Remove any existing run meta filter we added previously
    try:
        if _RUN_META_FILTER is not None and _RUN_META_FILTER in root.filters:
            root.removeFilter(_RUN_META_FILTER)
    except Exception:
        pass

    root.setLevel(logging.DEBUG)
    logging.captureWarnings(True)
    # attach a RunMetaFilter instance and keep a reference so stop_logging can remove it
    _RUN_META_FILTER = RunMetaFilter(_RUN_META)
    root.addFilter(_RUN_META_FILTER)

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
        dbg_fh.setLevel(logging.DEBUG)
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

    for name, lvl in cfg.get("override_levels", {}).items():
        try:
            logging.getLogger(name).setLevel(getattr(logging, str(lvl).upper()))
        except Exception:
            pass


def get_logger(name: Optional[str] = None) -> logging.Logger:
    return logging.getLogger(name) if name else logging.getLogger()


def get_adapter(name: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> logging.LoggerAdapter:
    logger = get_logger(name)
    combined = dict(_RUN_META or {})
    if extra:
        combined.update(extra)
    return logging.LoggerAdapter(logger, combined)


def stop_logging():
    """
    Stop queue listener, close queue, remove handlers and filters,
    and clear run meta so subsequent setup_logging starts clean.
    """
    global _LISTENER, _QUEUE, _RUN_META, _RUN_META_FILTER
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
    # remove RunMetaFilter if present
    try:
        if _RUN_META_FILTER is not None and _RUN_META_FILTER in root.filters:
            try:
                root.removeFilter(_RUN_META_FILTER)
            except Exception:
                pass
        _RUN_META_FILTER = None
    except Exception:
        pass

    # flush and close handlers
    for handler in list(root.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
    root.handlers = []
    # reset run meta
    _RUN_META = {}