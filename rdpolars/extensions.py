"""Public hooks for packages that add methods to the shared ``chem`` namespaces (protocol v1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rdpolars import _chem_namespace
from rdpolars.namespaces.dataframe import DataFrameChemNamespace
from rdpolars.namespaces.series import SeriesChemNamespace


def _guard(cls: type, name: str, overwrite: bool) -> None:
    # As in oepolars: refuse to shadow an rdpolars method without overwrite=True.
    if hasattr(cls, name) and not overwrite:
        raise ValueError(f"{cls.__name__} already defines {name!r}; pass overwrite=True to replace it")


def register_series_method(name: str, func: Callable[..., Any], *, overwrite: bool = False) -> None:
    """Expose *func* as ``series.chem.<name>`` for every provider's Series.

    :param name: Method name.
    :param func: Function taking the accessor instance (``self._series`` is the Series).
    :param overwrite: Replace an existing method instead of raising.
    :raises ValueError: If *name* is registered already or is an rdpolars method, and *overwrite* is false.
    """
    _guard(SeriesChemNamespace, name, overwrite)
    _chem_namespace.register_series_method("polars", name, func, overwrite=overwrite)


def register_dataframe_method(name: str, func: Callable[..., Any], *, overwrite: bool = False) -> None:
    """Expose *func* as ``df.chem.<name>`` (``self._df`` is the DataFrame).

    :param name: Method name.
    :param func: Function taking the accessor instance.
    :param overwrite: Replace an existing method instead of raising.
    :raises ValueError: If *name* is registered already or is an rdpolars method, and *overwrite* is false.
    """
    _guard(DataFrameChemNamespace, name, overwrite)
    _chem_namespace.register_dataframe_method("polars", name, func, overwrite=overwrite)
