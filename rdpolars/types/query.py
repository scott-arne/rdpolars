"""QueryType extension type for RDKit query molecules."""

import logging
import math
from enum import StrEnum
from typing import TypeAlias

import polars as pl
from rdkit import Chem, rdBase

from rdpolars._options import is_openeye_object
from rdpolars.exceptions import UnsupportedOptionError

log = logging.getLogger("rdpolars")


class QueryType(pl.BaseExtension):
    """Polars extension type for RDKit query molecules (registered as ``rdquery``).

    :param token: Opaque per-column token stored in the dtype metadata.
    """

    def __init__(self, token: str | None = None) -> None:
        super().__init__("rdquery", pl.Object, token)

    @property
    def token(self) -> str | None:
        """The per-column token, or ``None``."""
        return self.ext_metadata()


class QueryFormat(StrEnum):
    """Query string format. ``SMIRKS`` exists for name parity and always raises."""

    SMARTS = "smarts"
    SMIRKS = "smirks"


QueryFormatInput: TypeAlias = QueryFormat | str

_QUERY_FORMAT_BY_STRING: dict[str, QueryFormat] = {fmt.value: fmt for fmt in QueryFormat}


def _normalize_query_format(query_format: QueryFormatInput) -> QueryFormat:
    """Normalize a query format selector.

    :raises UnsupportedOptionError: For ``SMIRKS`` (F4).
    :raises ValueError: For unknown selectors.
    """
    fmt: QueryFormat | None = None
    if isinstance(query_format, QueryFormat):
        fmt = query_format
    elif isinstance(query_format, str):
        fmt = _QUERY_FORMAT_BY_STRING.get(query_format.casefold())
    if fmt is None:
        raise ValueError(f"Unsupported query_format: {query_format!r}")
    if fmt is QueryFormat.SMIRKS:
        raise UnsupportedOptionError(
            "query_format",
            query_format,
            instead="QueryFormat.SMARTS",
            reason="RDKit parses SMIRKS as reactions, not query molecules",
        )
    return fmt


def _parse_query_string(value: str, query_format: QueryFormatInput = QueryFormat.SMARTS) -> Chem.Mol | None:
    """Parse a SMARTS string; log a warning and return ``None`` when it does not parse."""
    _normalize_query_format(query_format)
    # The rdpolars warning replaces RDKit's own parse error output, as in rdpandas.
    with rdBase.BlockLogs():
        query = Chem.MolFromSmarts(value)
    if query is None:
        log.warning("Could not convert query from 'smarts': %s", value)
    return query


def _is_missing_query_value(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _coerce_query(value: object, query_format: QueryFormatInput = QueryFormat.SMARTS) -> Chem.Mol | None:
    """Coerce a scalar into query storage.

    :param value: SMARTS string, RDKit molecule (copied), ``None`` or NaN.
    :param query_format: Query format for string values.
    :returns: Query molecule or ``None``.
    :raises TypeError: For OpenEye objects and any other type.
    """
    if isinstance(value, str):
        return _parse_query_string(value.strip(), query_format)
    if isinstance(value, Chem.Mol):
        return Chem.Mol(value)
    if _is_missing_query_value(value):
        return None
    if is_openeye_object(value):
        raise TypeError(f"rdpolars cannot use OpenEye objects ({type(value).__name__}) as queries")
    raise TypeError(f"Cannot create a query from {type(value).__name__}")


def _copy_query(query: Chem.Mol, *, no_title: bool = False) -> Chem.Mol:
    """Copy a query molecule, optionally clearing ``_Name``."""
    copied = Chem.Mol(query)
    if no_title and copied.HasProp("_Name"):
        copied.ClearProp("_Name")
    return copied


pl.register_extension_type("rdquery", QueryType)
