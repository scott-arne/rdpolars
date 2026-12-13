"""Exceptions raised by rdpolars."""


class RDPolarsError(Exception):
    """Base exception for all rdpolars errors."""


class FileError(RDPolarsError):
    """File I/O errors (not found, permission denied, invalid format)."""


class UnsupportedFileFormat(RDPolarsError):
    """Unrecognized or unsupported molecule file format."""


class InvalidSMARTS(RDPolarsError):
    """Invalid SMARTS pattern for substructure search."""


class InvalidMolecule(RDPolarsError):
    """Molecule parsing or validation error."""


class LazyOperationError(RDPolarsError):
    """Molecule operation attempted on a LazyFrame without collect()."""


class UnsupportedOptionError(RDPolarsError, ValueError):
    """A parameter value that has an OpenEye meaning but no RDKit equivalent.

    :param parameter: Name of the parameter.
    :param value: The rejected value.
    :param instead: The RDKit option to use instead, when one exists.
    :param reason: Why RDKit has no equivalent, when that helps the reader.
    """

    def __init__(
        self,
        parameter: str,
        value: object,
        instead: str | None = None,
        reason: str | None = None,
    ) -> None:
        message = f"{parameter}={value!r} is not supported by rdpolars"
        if reason:
            message += f": {reason}"
        if instead:
            message += f"; use {instead} instead"
        super().__init__(message)
        self.parameter = parameter
        self.value = value
        self.instead = instead
