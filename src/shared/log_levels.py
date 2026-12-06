"""Níveis comuns de log do Aether."""

import logging


TRACE = 5
logging.addLevelName(TRACE, "TRACE")

LEVEL_FILES = {
    TRACE: "trace",
    logging.DEBUG: "debug",
    logging.INFO: "info",
    logging.WARNING: "warn",
    logging.ERROR: "error",
    logging.CRITICAL: "critical",
}
