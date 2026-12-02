"""Visible, once-per-mechanism serving evidence, independent of op-list logging."""

import logging


def get_logger(name):
    logger = logging.getLogger("flagos.minicpm." + name.rsplit(".", 1)[-1])
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(levelname)s] [%(name)s] %(message)s")
        )
        logger.addHandler(handler)
    logger.propagate = False
    return logger
