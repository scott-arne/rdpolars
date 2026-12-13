"""LazyFrame namespace for RDKit chemistry operations.

Molecule operations need eager evaluation; use ``.collect()`` and the DataFrame namespace.
"""

import polars as pl

from rdpolars.exceptions import LazyOperationError
from rdpolars.types import MoleculeType
from rdpolars.types.query import QueryFormat, QueryFormatInput


def _eager_only(method: str, hint: str) -> LazyOperationError:
    return LazyOperationError(f"{method}() requires eager evaluation. Use {hint} instead.")


class LazyFrameChemNamespace:
    """RDKit chemistry operations on a Polars LazyFrame, reached as ``lf.chem.*``."""

    def __init__(self, lf: pl.LazyFrame) -> None:
        self._lf = lf

    def has_molecule_columns(self) -> bool:
        """Whether the schema has any MoleculeType column."""
        return any(isinstance(dtype, MoleculeType) for dtype in self._lf.collect_schema().values())

    def molecule_columns(self) -> list[str]:
        """Names of the MoleculeType columns."""
        return [name for name, dtype in self._lf.collect_schema().items() if isinstance(dtype, MoleculeType)]

    def to_smiles(self, column: str) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("to_smiles", "lf.collect()['column'].chem.to_smiles()")

    def substructure_search(self, column: str, pattern: str) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("substructure_search", "lf.collect().chem.substructure_search()")

    def substructure_filter(self, column: str, pattern: str) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("substructure_filter", "lf.collect().chem.substructure_filter()")

    def filter_valid(self, columns: str | list[str] | None = None) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("filter_valid", "lf.collect().chem.filter_valid()")

    def as_molecule(self, columns: str | list[str]) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("as_molecule", "lf.collect().chem.as_molecule()")

    def as_query(
        self,
        columns: str | list[str],
        *,
        query_format: QueryFormatInput = QueryFormat.SMARTS,
        no_title: bool = False,
    ) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("as_query", "lf.collect().chem.as_query()")

    def detect_molecule_columns(self) -> None:
        """Not supported on LazyFrames.

        :raises LazyOperationError: Always.
        """
        raise _eager_only("detect_molecule_columns", "lf.collect().chem.detect_molecule_columns()")
