"""pandas interoperability for rdpolars."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import polars as pl
from rdkit import Chem
from rdkit.DataStructs import ExplicitBitVect

from rdpolars.types import DisplayType, FingerprintType, MoleculeType, QueryType
from rdpolars.types.display import _copy_display

if TYPE_CHECKING:
    import pandas as pd


def _rdpandas_kind(dtype: Any) -> str | None:
    """Return ``molecule``/``query``/``display``/``fingerprint`` for an rdpandas dtype, else None.

    rdpandas is looked up in ``sys.modules`` so that rdpolars never imports it.
    """
    rdpandas = sys.modules.get("rdpandas")
    if rdpandas is None:
        return None
    for kind, class_name in (("molecule", "MoleculeDtype"), ("query", "QueryDtype"),
                             ("display", "DisplayDtype"), ("fingerprint", "FingerprintDtype")):
        dtype_class = getattr(rdpandas, class_name, None)
        if dtype_class is not None and isinstance(dtype, dtype_class):
            return kind
    return None


def from_pandas(df: pd.DataFrame) -> pl.DataFrame:
    """Convert a pandas DataFrame to polars, turning rdpandas columns into rdpolars columns.

    Values are copied, so the two frames share no molecule, display or fingerprint objects.

    :param df: pandas DataFrame, optionally with rdpandas extension columns.
    :returns: polars DataFrame.
    :raises ValueError: If *df* has duplicate column labels, which polars cannot hold.
    """
    duplicates = df.columns[df.columns.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(f"Cannot convert a DataFrame with duplicate column labels: {duplicates}")
    polars_series: list[pl.Series] = []
    for col in df.columns:
        values = df[col].tolist()
        kind = _rdpandas_kind(df[col].dtype)
        if kind == "molecule":
            series = pl.Series(col, [Chem.Mol(v) if isinstance(v, Chem.Mol) else None for v in values],
                               dtype=MoleculeType())
        elif kind == "query":
            series = pl.Series(col, [Chem.Mol(v) if isinstance(v, Chem.Mol) else None for v in values],
                               dtype=QueryType())
        elif kind == "display":
            series = pl.Series(col, [_copy_display(v) for v in values], dtype=DisplayType())
        elif kind == "fingerprint":
            fps = [ExplicitBitVect(v.ToBinary()) if isinstance(v, ExplicitBitVect) else None for v in values]
            series = pl.Series(col, fps, dtype=FingerprintType())
        else:
            series = pl.Series(col, values)
        polars_series.append(series)
    return pl.DataFrame(polars_series)
