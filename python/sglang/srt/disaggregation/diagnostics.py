"""Best-effort EPD evidence only. Never use these fields to decide health."""

import json
import logging
import math
import os
import queue
import random
import sys
import threading
import time
import uuid

logger = logging.getLogger(__name__)
BOOT_ID = uuid.uuid4().hex
_WINDOW = 0
_COUNT = 0
_DROPPED = 0

_LOG_QUEUE = queue.Queue(maxsize=4096)
_LOG_THREAD = None
_LOG_LOCK = threading.Lock()
_ERROR_QUEUE = queue.Queue(maxsize=1)
_ERROR_THREAD = None
_ERROR_LOCK = threading.Lock()
_NEXT_ERROR_TIME = 0.0


def _after_fork():
    global BOOT_ID, _LOG_THREAD, _LOG_LOCK, _LOG_QUEUE
    global _ERROR_THREAD, _ERROR_LOCK, _ERROR_QUEUE, _NEXT_ERROR_TIME
    BOOT_ID = uuid.uuid4().hex
    _LOG_THREAD = None
    _LOG_LOCK = threading.Lock()
    _LOG_QUEUE = queue.Queue(maxsize=4096)
    _ERROR_QUEUE = queue.Queue(maxsize=1)
    _ERROR_THREAD = None
    _ERROR_LOCK = threading.Lock()
    _NEXT_ERROR_TIME = 0.0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _error_worker():
    global _DROPPED
    while True:
        error_logger, message, args, exc_info = _ERROR_QUEUE.get()
        try:
            error_logger.error(message, *args, exc_info=exc_info)
        except Exception:
            # A broken logging sink cannot report its own failure recursively.
            _DROPPED += 1
        finally:
            _ERROR_QUEUE.task_done()
            del args, exc_info


def log_error_async(error_logger, message, *args, exc_info=None):
    """Submit to the bounded diagnostic worker; a full queue drops the record."""
    global _ERROR_THREAD, _DROPPED
    try:
        if _ERROR_THREAD is None or not _ERROR_THREAD.is_alive():
            with _ERROR_LOCK:
                if _ERROR_THREAD is None or not _ERROR_THREAD.is_alive():
                    _ERROR_THREAD = threading.Thread(
                        target=_error_worker, daemon=True, name="epd-diagnostic-errors"
                    )
                    _ERROR_THREAD.start()
        _ERROR_QUEUE.put_nowait((error_logger, message, args, exc_info))
    except Exception:
        # Thread/queue creation may itself fail; diagnostics remain best effort.
        _DROPPED += 1


def _report_error(operation):
    global _NEXT_ERROR_TIME
    with _ERROR_LOCK:
        now = time.monotonic()
        if now < _NEXT_ERROR_TIME:
            return
        _NEXT_ERROR_TIME = now + 60.0
    log_error_async(
        logger, "EPD diagnostics failed during %s", operation, exc_info=sys.exc_info()
    )


def _config_value(name, parse, default, valid):
    try:
        value = parse(os.getenv(name, str(default)))
        if not valid(value):
            raise ValueError("invalid diagnostic configuration")
        return value
    except (TypeError, ValueError, OverflowError):
        _report_error(name)
        return default


def _log_worker():
    global _DROPPED
    while True:
        record = _LOG_QUEUE.get()
        try:
            logger.info(
                "EPD_DIAGNOSTIC %s", json.dumps(record, default=str, ensure_ascii=False)
            )
        except Exception:
            _DROPPED += 1
            _report_error("event logging")


def _enqueue(record):
    global _LOG_THREAD
    # Lazy after fork; no logging thread is created while loading model modules.
    if _LOG_THREAD is None or not _LOG_THREAD.is_alive():
        with _LOG_LOCK:
            if _LOG_THREAD is None or not _LOG_THREAD.is_alive():
                _LOG_THREAD = threading.Thread(
                    target=_log_worker, daemon=True, name="epd-diagnostic"
                )
                _LOG_THREAD.start()
    _LOG_QUEUE.put_nowait(record)


_LIMIT = _config_value("SGLANG_EPD_DIAGNOSTICS_LOG_RATE", int, 0, lambda x: x >= 0)
_SAMPLE = _config_value(
    "SGLANG_EPD_DIAGNOSTICS_FAILURE_SAMPLE",
    float,
    1.0,
    lambda x: math.isfinite(x) and 0 <= x <= 1,
)


def enabled(kind):
    return os.getenv("SGLANG_EPD_DIAGNOSTICS_" + kind.upper(), "1").lower() in (
        "1",
        "true",
    )


def emit(event, **fields):
    global _WINDOW, _COUNT, _DROPPED
    try:
        window = int(time.monotonic())
        if window != _WINDOW:
            _WINDOW, _COUNT = window, 0
        if random.random() >= _SAMPLE or (_LIMIT and _COUNT >= _LIMIT):
            _DROPPED += 1
            return
        _COUNT += 1
        _enqueue(
            {
                "event": event,
                "time_unix_ms": time.time() * 1000,
                "boot_id": BOOT_ID,
                "pod": os.getenv("HOSTNAME", "unknown"),
                "pid": os.getpid(),
                "log_dropped_total": _DROPPED,
                **fields,
            }
        )
    except Exception:
        _DROPPED += 1
        _report_error("event enqueue")


def log_admission(scheduler, req, stage, **fields):
    """Report the first observation of each PD admission gate for this attempt."""
    if getattr(scheduler, "_log_pd_admission", False) is not True:
        return
    attempt = req.prefill_attempt_count
    seen = getattr(req, "_pd_admission_stages", None)
    if seen is None:
        seen = req._pd_admission_stages = set()
    key = (attempt, stage)
    if key in seen:
        return
    seen.add(key)
    emit(
        "pd_admission",
        rid=req.rid,
        bootstrap_room=req.bootstrap_room,
        stage=stage,
        attempt=attempt,
        cpu_ns=time.monotonic_ns(),
        metadata_free=scheduler.req_to_metadata_buffer_idx_allocator.available_size(),
        waiting=len(scheduler.waiting_queue),
        **fields,
    )


def cancel_fields(obj):
    return {
        "cancel_source": getattr(obj, "cancel_source", None) or "unknown",
        "cancel_reason": getattr(obj, "cancel_reason", None)
        or getattr(obj, "abort_message", None)
        or "unknown",
        "attempt_id": getattr(obj, "attempt_id", None),
    }


def attach_cancel(req, abort_req, stage, **fields):
    """Store diagnostics on existing request/transport; do not change its state."""
    try:
        metadata = cancel_fields(abort_req)
        for key, value in metadata.items():
            setattr(req, key, value)
        req.cancel_observed_unix_ms = time.time() * 1000
        if enabled("cancel_events"):
            emit(
                "cancel_received",
                rid=getattr(req, "rid", None),
                bootstrap_room=getattr(req, "bootstrap_room", None),
                stage=stage,
                **metadata,
                **fields,
            )
    except Exception:
        _report_error("cancel metadata")


def failure_counter(metric, req, *, error=None, **fields):
    if enabled("failure_counter_events"):
        emit(
            "failure_counter_increment",
            metric=f"sglang:num_{metric}_reqs_total",
            increment=1,
            failure_event_id=uuid.uuid4().hex,
            rid=getattr(req, "rid", None),
            bootstrap_room=getattr(req, "bootstrap_room", None),
            error=error,
            **cancel_fields(req),
            **fields,
        )
