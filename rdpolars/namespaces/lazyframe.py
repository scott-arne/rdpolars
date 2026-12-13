"""LazyFrame namespace for RDKit chemistry operations; Task 46 adds the methods."""

import polars as pl


class LazyFrameChemNamespace:
    """RDKit chemistry operations on a Polars LazyFrame, reached as ``lf.chem.*``."""

    def __init__(self, lf: pl.LazyFrame) -> None:
        self._lf = lf
