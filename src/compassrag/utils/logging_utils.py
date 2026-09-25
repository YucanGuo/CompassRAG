import logging

def get_logger(name: str) -> logging.Logger:
    """Return the named logger configured by the application entry point.

    Args:
        name (str): Logger name, typically the module's `__name__`.

    Returns:
        logging.Logger: The requested logger.
    """
    return logging.getLogger(name)
