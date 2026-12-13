"""rdpolars: RDKit integration with Polars DataFrames."""

import logging

__version__ = "0.1.0"

log = logging.getLogger("rdpolars")


class LevelSpecificFormatter(logging.Formatter):
    """A logging formatter that prefixes every level but INFO."""

    NORMAL_FORMAT = "%(message)s"
    LEVEL_SPECIFIC_FORMAT = "%(levelname)s: %(message)s"

    def __init__(self) -> None:
        super().__init__(fmt=self.NORMAL_FORMAT, datefmt=None, style="%")

    def format(self, record: logging.LogRecord) -> str:
        if record.levelno == logging.INFO:
            self._style._fmt = self.NORMAL_FORMAT
        else:
            self._style._fmt = self.LEVEL_SPECIFIC_FORMAT
        return logging.Formatter.format(self, record)


_handler = logging.StreamHandler()
_handler.setLevel(logging.DEBUG)
_handler.setFormatter(LevelSpecificFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)

from rdpolars.exceptions import (  # noqa: E402
    FileError,
    InvalidMolecule,
    InvalidSMARTS,
    LazyOperationError,
    RDPolarsError,
    UnsupportedFileFormat,
    UnsupportedOptionError,
)

__all__ = [
    "__version__",
    "RDPolarsError",
    "FileError",
    "UnsupportedFileFormat",
    "InvalidSMARTS",
    "InvalidMolecule",
    "LazyOperationError",
    "UnsupportedOptionError",
]
