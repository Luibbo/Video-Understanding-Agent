"""One place to turn on readable logging for the whole app.

Library modules only ever call ``logging.getLogger(__name__)`` and log; they
never configure handlers. The entry points (``main`` and the Gradio ``launch``)
call :func:`setup_logging` once so those messages actually reach the console.

Set the ``VUA_LOG_LEVEL`` env var (e.g. ``DEBUG``) to change verbosity without
touching code.
"""

from __future__ import annotations

import logging
import os
import warnings

_CONFIGURED = False


def setup_logging(level: str | int | None = None) -> None:
    """Configure root logging once. Safe to call repeatedly (later calls no-op)."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = level or os.environ.get("VUA_LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Quiet chatty third-party loggers so our own INFO lines stand out.
    for noisy in ("httpx", "httpcore", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # bitsandbytes' 4-bit kernels trip a torch FutureWarning about _check_is_size
    # on every generate(); it's an upstream deprecation we can't fix, so hide it
    # to keep the logs readable. Narrow match so nothing else is suppressed.
    warnings.filterwarnings("ignore", message=".*_check_is_size.*")

    _CONFIGURED = True
