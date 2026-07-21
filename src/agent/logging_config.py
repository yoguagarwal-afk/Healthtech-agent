"""Logging for the agent.

Logs go to a file (default logs/agent.log), not the console, so stdout is left
for the answer. Pass console=True (CLI: --log-console) to also stream to stderr
and watch a run live.

INFO is the flow: each node's entry, its decision, and short one-line summaries
(counts, PMIDs, scores, the query). DEBUG adds the full artifacts: every
abstract's score and the grader's reason, PMID lists, abstract sizes.

Every line carries a short run=<id> so repeated runs don't get mixed up. The
file is append mode so runs pile up.

Importing agent attaches only a NullHandler (see agent/__init__.py), so nothing
prints until an entrypoint calls configure_logging(). A host that embeds us owns
its own logging; we don't touch the root logger.

Privacy: full abstract text stays at DEBUG. The question is logged at INFO in
the run banner since this is the dev CLI, but a question can hold PII, so a host
running in prod should drop the level or redact first.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid
from pathlib import Path

_LOGGER_NAME = "agent"

# Default log path, relative to the working dir. Override with --log-file.
DEFAULT_LOG_FILE = "logs/agent.log"

# Current run id. new_run_id() sets it, the filter below stamps every record.
_run_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="-")

# File keeps the full date (spans days); console just needs the clock.
_FILE_FORMAT = "%(asctime)s │ %(levelname)-5s │ run=%(run_id)s │ %(name)s │ %(message)s"
_FILE_DATEFMT = "%Y-%m-%d %H:%M:%S"
_CONSOLE_FORMAT = "%(asctime)s │ %(levelname)-5s │ run=%(run_id)s │ %(message)s"
_CONSOLE_DATEFMT = "%H:%M:%S"


class _RunIdFilter(logging.Filter):
    """Stamp the current run id onto every record so the format can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _run_id_var.get()
        return True


def new_run_id() -> str:
    """Start a new run id for this context and return it."""
    rid = uuid.uuid4().hex[:8]
    _run_id_var.set(rid)
    return rid


def get_logger(name: str) -> logging.Logger:
    """A child logger under the agent namespace, e.g. one per node."""
    return logging.getLogger(name)


def configure_logging(
    level: str = "INFO",
    log_file: str | None = None,
    console: bool = False,
) -> Path:
    """Send the agent logger to a file, and optionally the console.

    level is INFO or DEBUG. log_file defaults to logs/agent.log (parent dirs
    created, append mode). console=True also streams to stderr. Returns the log
    path so the caller can tell the user where to look. Safe to call twice.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)

    path = Path(log_file) if log_file else Path(DEFAULT_LOG_FILE)

    if getattr(logger, "_ht_configured", False):
        # already wired, just take the new level
        return getattr(logger, "_ht_log_path", path)

    path.parent.mkdir(parents=True, exist_ok=True)
    run_filter = _RunIdFilter()

    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_FILE_DATEFMT))
    file_handler.addFilter(run_filter)
    logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(
            logging.Formatter(_CONSOLE_FORMAT, datefmt=_CONSOLE_DATEFMT)
        )
        console_handler.addFilter(run_filter)
        logger.addHandler(console_handler)

    # don't propagate to root, else we get duplicate lines if the host set it up
    logger.propagate = False
    logger._ht_configured = True  # type: ignore[attr-defined]
    logger._ht_log_path = path  # type: ignore[attr-defined]
    return path
