"""
Shared logging setup: console + a per-run file handler under
results/logs/, so a long unattended GPU sweep can be grepped/tailed
after the fact instead of only living in a terminal's scrollback.
"""
import logging
import os

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
LOG_DIR = os.path.join(RESULTS_DIR, "logs")

_configured_loggers = set()


def get_logger(name: str, run_name: str = None) -> logging.Logger:
    """Returns a logger named `name`. If `run_name` is given and this is
    the first call for that run, also attaches a file handler writing to
    results/logs/<run_name>.log."""
    logger = logging.getLogger(name)
    if name not in _configured_loggers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
        _configured_loggers.add(name)

    if run_name is not None:
        os.makedirs(LOG_DIR, exist_ok=True)
        file_path = os.path.join(LOG_DIR, f"{run_name}.log")
        already_has_file_handler = any(
            isinstance(h, logging.FileHandler) and h.baseFilename == os.path.abspath(file_path)
            for h in logger.handlers
        )
        if not already_has_file_handler:
            file_handler = logging.FileHandler(file_path)
            file_handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(file_handler)

    return logger
