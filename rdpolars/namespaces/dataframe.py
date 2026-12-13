"""DataFrame namespace for RDKit chemistry operations; Task 46 adds the methods."""

import polars as pl


class DataFrameChemNamespace:
    """RDKit chemistry operations on a Polars DataFrame, reached as ``df.chem.*``."""

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df
