"""Lazy scan functions for molecular data formats.

Molecules are read eagerly; downstream select/filter operations are optimised lazily.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import polars as pl

from rdpolars.io.readers import FilePath, read_molecule_csv, read_parquet, read_sdf, read_smi
from rdpolars.types.molecule import MoleculeTypeInput


def scan_sdf(
    filepath: FilePath,
    *,
    flavor: None = None,
    molecule_column: str = "Molecule",
    title_column: str | None = "Title",
    sd_data: bool = True,
    usecols: Iterable[str] | None = None,
    numeric_columns: Iterable[str] | None = None,
    molecule_type: MoleculeTypeInput = None,
    no_title: bool = False,
    reader_options: Mapping[str, Any] | None = None,
) -> pl.LazyFrame:
    """Lazily read an SDF file; parameters as :func:`rdpolars.read_sdf`."""
    return read_sdf(
        filepath, flavor=flavor, molecule_column=molecule_column, title_column=title_column, sd_data=sd_data,
        usecols=usecols, numeric_columns=numeric_columns, molecule_type=molecule_type, no_title=no_title,
        reader_options=reader_options,
    ).lazy()


def scan_smi(
    filepath: FilePath,
    *,
    molecule_column: str = "Molecule",
    title_column: str | None = "Title",
    molecule_type: MoleculeTypeInput = None,
    no_title: bool = False,
    reader_options: Mapping[str, Any] | None = None,
) -> pl.LazyFrame:
    """Lazily read a SMILES file; parameters as :func:`rdpolars.read_smi`."""
    return read_smi(
        filepath, molecule_column=molecule_column, title_column=title_column, molecule_type=molecule_type,
        no_title=no_title, reader_options=reader_options,
    ).lazy()


def scan_molecule_csv(
    filepath: FilePath,
    *,
    smiles_column: str,
    molecule_column: str = "Molecule",
    drop_smiles: bool = True,
    molecule_type: MoleculeTypeInput = None,
    no_title: bool = False,
    reader_options: Mapping[str, Any] | None = None,
    **csv_kwargs: Any,
) -> pl.LazyFrame:
    """Lazily read a CSV with a SMILES column; parameters as :func:`rdpolars.read_molecule_csv`."""
    return read_molecule_csv(
        filepath, smiles_column=smiles_column, molecule_column=molecule_column, drop_smiles=drop_smiles,
        molecule_type=molecule_type, no_title=no_title, reader_options=reader_options, **csv_kwargs,
    ).lazy()


def scan_parquet(
    filepath: FilePath,
    *,
    molecule_columns: Iterable[str] | None = None,
    **parquet_kwargs: Any,
) -> pl.LazyFrame:
    """Lazily read a Parquet file; parameters as :func:`rdpolars.read_parquet`."""
    return read_parquet(filepath, molecule_columns=molecule_columns, **parquet_kwargs).lazy()
