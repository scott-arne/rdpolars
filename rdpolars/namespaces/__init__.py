"""Register rdpolars's namespaces as the RDKit provider of the shared ``.chem`` accessor."""

import polars as pl

from rdpolars import _chem_namespace
from rdpolars.namespaces.dataframe import DataFrameChemNamespace
from rdpolars.namespaces.lazyframe import LazyFrameChemNamespace
from rdpolars.namespaces.series import SeriesChemNamespace
from rdpolars.types import DisplayType, FingerprintType, MoleculeType, QueryType

_OWNED_TYPES = (MoleculeType, QueryType, DisplayType, FingerprintType)


def owns_dtype(dtype: pl.DataType) -> bool:
    """Return whether *dtype* is one of rdpolars's extension types."""
    return isinstance(dtype, _OWNED_TYPES)


PROVIDER = _chem_namespace.ChemProvider(
    name="rdpolars",
    toolkit="rdkit",
    owns_dtype=owns_dtype,
    series_namespace=SeriesChemNamespace,
    dataframe_namespace=DataFrameChemNamespace,
    lazyframe_namespace=LazyFrameChemNamespace,
)
_chem_namespace.register_provider("polars", PROVIDER)

__all__ = ["SeriesChemNamespace", "DataFrameChemNamespace", "LazyFrameChemNamespace", "PROVIDER", "owns_dtype"]
