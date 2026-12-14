"""DataFrame namespace for RDKit chemistry operations."""

import logging
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import polars as pl
from rdkit import Chem, rdBase

from rdpolars._options import require_none
from rdpolars._writers import atomic_path, write_molecules
from rdpolars.namespaces.series import SeriesChemNamespace
from rdpolars.types import DisplayType, FingerprintType, MoleculeType, QueryType
from rdpolars.types.molecule import MoleculeTypeInput, _normalize_molecule_type
from rdpolars.types.query import QueryFormat, QueryFormatInput, _normalize_query_format
from rdpolars.util import get_format, mol_to_bytes

log = logging.getLogger("rdpolars")

_SMILES_CHARS = set("0123456789()[]=#@+\\/-.")


def _is_likely_smiles(val: str) -> bool:
    """True when *val* parses as SMILES and has SMILES punctuation or more than one atom.

    The second condition keeps short words such as "a" or "c" from counting as SMILES.
    """
    mol = Chem.MolFromSmiles(val)
    if mol is None:
        return False
    return any(c in _SMILES_CHARS for c in val) or mol.GetNumAtoms() > 1


def _as_list(columns: str | Iterable[str]) -> list[str]:
    return [columns] if isinstance(columns, str) else list(columns)


def _is_object_backed(dtype: pl.DataType) -> bool:
    """Tell whether *dtype* is ``pl.Object`` or an extension type stored as ``pl.Object``."""
    return dtype == pl.Object or (dtype.is_extension() and dtype.ext_storage() == pl.Object)


class DataFrameChemNamespace:
    """RDKit chemistry operations on a Polars DataFrame, reached as ``df.chem.*``."""

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df

    def _check_columns(self, columns: list[str]) -> None:
        for col in columns:
            if col not in self._df.columns:
                raise KeyError(f"Column '{col}' not found in DataFrame")

    def _require_molecule_column(self, column: str) -> None:
        if column not in self._df.columns:
            raise KeyError(f"Column not found: {column}")
        if not isinstance(self._df.schema[column], MoleculeType):
            raise TypeError(f"Column '{column}' is not MoleculeType, got {self._df.schema[column]}")

    def _molecules_for_writing(
        self, molecule_column: str, title_column: str | None, sd_columns: Iterable[str] | None
    ) -> Iterator[Chem.Mol]:
        """Yield copies of the present molecules with titles and SD properties applied.

        Missing rows are skipped, as oepolars does; title and SD columns that do not exist are ignored, as there.
        Rows are read only when the writer starts consuming, after it has checked its options.
        """
        sd_cols = [c for c in (sd_columns or []) if c in self._df.columns]
        titles = self._df[title_column].to_list() if title_column and title_column in self._df.columns else None
        sd_values = {c: self._df[c].to_list() for c in sd_cols}
        for row, mol in enumerate(self._df[molecule_column].to_list()):
            if not isinstance(mol, Chem.Mol):
                continue
            copy = Chem.Mol(mol)
            if titles is not None and titles[row] is not None:
                copy.SetProp("_Name", str(titles[row]))
            for col, values in sd_values.items():
                if values[row] is not None:
                    copy.SetProp(col, str(values[row]))
            yield copy

    def with_token(self, column: str, token: str | None) -> pl.DataFrame:
        """Return a frame whose *column* carries *token*; objects are shared, not copied.

        :param column: Name of an rdpolars extension column.
        :param token: New token, or ``None`` to clear it.
        :returns: The new frame.
        :raises TypeError: If *column* is not an rdpolars extension column.
        """
        dtype = self._df.schema[column]
        if not isinstance(dtype, MoleculeType | QueryType | DisplayType | FingerprintType):
            raise TypeError(f"Column {column!r} has dtype {dtype}; with_token needs an rdpolars extension column")
        series = pl.Series(column, self._df.get_column(column).to_list(), dtype=type(dtype)(token))
        return self._df.with_columns(series)

    def as_molecule(
        self,
        columns: str | Iterable[str],
        *,
        molecule_format: str | None = None,
        molecule_type: MoleculeTypeInput = None,
        no_title: bool = False,
        reader_options: Mapping[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Convert column(s) to MoleculeType; parameters as ``SeriesChemNamespace.as_molecule``.

        :returns: A new frame with the columns converted.
        :raises KeyError: If a column does not exist.
        :raises UnsupportedOptionError: For OpenEye format names or integer constants, or OpenEye molecule types.
        """
        # Checked here too, so an empty column list rejects the same options as the Series method.
        get_format(molecule_format)
        if molecule_type is not None:
            _normalize_molecule_type(molecule_type)
        cols = _as_list(columns)
        self._check_columns(cols)
        result = self._df.clone()
        for col in cols:
            result = result.with_columns(
                SeriesChemNamespace(result[col]).as_molecule(
                    molecule_format, molecule_type, no_title=no_title, reader_options=reader_options
                )
            )
        return result

    def as_query(
        self,
        columns: str | Iterable[str],
        *,
        query_format: QueryFormatInput = QueryFormat.SMARTS,
        no_title: bool = False,
    ) -> pl.DataFrame:
        """Convert column(s) to QueryType.

        :returns: A new frame with the columns converted.
        :raises KeyError: If a column does not exist.
        :raises UnsupportedOptionError: For ``SMIRKS``.
        """
        query_format = _normalize_query_format(query_format)
        cols = _as_list(columns)
        self._check_columns(cols)
        result = self._df.clone()
        for col in cols:
            if isinstance(result.schema[col], QueryType) and not no_title:
                continue
            result = result.with_columns(SeriesChemNamespace(result[col]).as_query(query_format, no_title=no_title))
        return result

    def filter_valid(self, columns: str | Iterable[str] | None = None) -> pl.DataFrame:
        """Drop rows with missing or invalid values in *columns*.

        Molecule and query columns keep rows whose value is present and has atoms; other named columns keep
        non-null rows, as in oepolars.

        :param columns: Column name(s), or ``None`` for every MoleculeType column.
        :returns: The filtered frame.
        :raises KeyError: If a column does not exist.
        """
        if columns is None:
            cols = [c for c, dtype in self._df.schema.items() if isinstance(dtype, MoleculeType)]
        else:
            cols = _as_list(columns)
            self._check_columns(cols)
        mask = pl.Series("valid", [True] * len(self._df), dtype=pl.Boolean)
        for col in cols:
            if isinstance(self._df.schema[col], MoleculeType | QueryType):
                mask = mask & SeriesChemNamespace(self._df[col]).is_valid()
            else:
                mask = mask & self._df[col].is_not_null()
        return self._df.filter(mask)

    def substructure_search(self, column: str, pattern: str | Chem.Mol, *, adjustH: bool = False) -> pl.DataFrame:
        """Rows whose molecule matches *pattern*; missing and empty molecules do not match.

        :raises KeyError: If the column does not exist.
        """
        if column not in self._df.columns:
            raise KeyError(f"Column '{column}' not found in DataFrame")
        return self._df.filter(SeriesChemNamespace(self._df[column]).substructure_search(pattern, adjustH=adjustH))

    def substructure_filter(self, column: str, pattern: str | Chem.Mol, *, adjustH: bool = False) -> pl.DataFrame:
        """Rows whose molecule does not match *pattern*, so missing and empty molecules stay (spec section 14).

        :raises KeyError: If the column does not exist.
        """
        if column not in self._df.columns:
            raise KeyError(f"Column '{column}' not found in DataFrame")
        return self._df.filter(SeriesChemNamespace(self._df[column]).substructure_filter(pattern, adjustH=adjustH))

    def detect_molecule_columns(self, *, sample_size: int = 25) -> pl.DataFrame:
        """Convert Object columns holding mostly ``Chem.Mol`` and String columns holding mostly SMILES.

        :param sample_size: Maximum number of non-null values sampled per column.
        :returns: A new frame with the detected columns converted.
        """
        to_convert: list[str] = []
        for col in self._df.columns:
            dtype = self._df.schema[col]
            if isinstance(dtype, MoleculeType):
                continue
            sample = self._df[col].drop_nulls().head(sample_size).to_list()
            if not sample:
                continue
            if dtype == pl.Object:
                hits = sum(1 for val in sample if isinstance(val, Chem.Mol))
            elif dtype == pl.String:
                with rdBase.BlockLogs():
                    hits = sum(1 for val in sample if _is_likely_smiles(val))
            else:
                continue
            if hits > len(sample) / 2:
                to_convert.append(col)
        return self.as_molecule(to_convert) if to_convert else self._df.clone()

    def write_sdf(
        self,
        filepath: str | Path,
        *,
        molecule_column: str,
        title_column: str | None = None,
        sd_columns: Iterable[str] | None = None,
        flavor: None = None,
        writer_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Write molecules as SDF (or the format the extension names), one record per conformer.

        Each record carries the molecule's own properties plus *sd_columns*. Missing molecules are skipped. The
        file is written atomically; see :func:`rdpolars._writers.write_molecules`.

        :param filepath: Output path; ``.gz`` compresses.
        :param molecule_column: MoleculeType column to write.
        :param title_column: Column whose values replace the titles.
        :param sd_columns: Columns written as SD tags.
        :param flavor: Must be ``None``; use *writer_options*.
        :param writer_options: ``SDWriter`` settings ``forceV3000``, ``kekulize``, ``props``, and ``confId``.
        :raises KeyError: If *molecule_column* does not exist.
        :raises TypeError: If *molecule_column* is not MoleculeType, or for a bad writer option.
        :raises UnsupportedOptionError: If *flavor* is not ``None``.
        """
        require_none("flavor", flavor, instead="writer_options")
        self._require_molecule_column(molecule_column)
        mols = self._molecules_for_writing(molecule_column, title_column, sd_columns)
        write_molecules(filepath, mols, default_format="sdf", writer_options=writer_options)

    def write_smi(
        self,
        filepath: str | Path,
        *,
        molecule_column: str,
        title_column: str | None = None,
        flavor: None = None,
        writer_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Write molecules as ``SMILES title`` lines (or the format the extension names).

        Missing molecules are skipped, and empty ones with a warning. The file is written atomically.

        :param flavor: Must be ``None``; use *writer_options* (``MolToSmiles`` keywords).
        :raises KeyError: If *molecule_column* does not exist.
        :raises TypeError: If *molecule_column* is not MoleculeType, or for a bad writer option.
        :raises UnsupportedOptionError: If *flavor* is not ``None``.
        """
        require_none("flavor", flavor, instead="writer_options")
        self._require_molecule_column(molecule_column)
        mols = self._molecules_for_writing(molecule_column, title_column, None)
        write_molecules(filepath, mols, default_format="smiles", writer_options=writer_options)

    def write_molecule_csv(
        self,
        filepath: str | Path,
        *,
        molecule_column: str,
        smiles_column: str = "smiles",
        smiles_flavor: None = None,
        drop_molecule: bool = True,
        smiles_options: Mapping[str, Any] | None = None,
        **csv_kwargs: Any,
    ) -> None:
        """Write the frame to CSV with the molecules as SMILES; the file is written atomically.

        :param smiles_column: Name of the SMILES column; the molecule column's own name replaces it in place.
        :param smiles_flavor: Must be ``None``; use *smiles_options* (``MolToSmiles`` keywords).
        :param drop_molecule: Leave the molecule column out of the file. When ``False`` it is kept and written as
            SMILES, like every other MoleculeType column in the frame.
        :param csv_kwargs: Passed to ``pl.DataFrame.write_csv``.
        :raises KeyError: If *molecule_column* does not exist.
        :raises TypeError: If *molecule_column* is not MoleculeType, for a bad SMILES option, or if a column that is
            not MoleculeType is still Object-backed (another extension type or a plain ``pl.Object`` column), which
            CSV cannot hold.
        :raises UnsupportedOptionError: If *smiles_flavor* is not ``None``.
        """
        require_none("smiles_flavor", smiles_flavor, instead="smiles_options")
        self._require_molecule_column(molecule_column)
        try:
            Chem.MolToSmiles(Chem.Mol(), **dict(smiles_options or {}))
        except TypeError as err:
            raise TypeError(f"smiles_options does not fit MolToSmiles: {err}") from err
        smiles = SeriesChemNamespace(self._df[molecule_column]).to_smiles(smiles_options=smiles_options)
        df_out = self._df.clone().with_columns(smiles.alias(smiles_column))
        if drop_molecule and smiles_column != molecule_column:
            df_out = df_out.drop(molecule_column)
        # The CSV writer cannot hold Object-backed columns, so retained molecule columns go out as SMILES.
        remaining = [c for c, dtype in df_out.schema.items() if isinstance(dtype, MoleculeType)]
        if remaining:
            df_out = df_out.with_columns(
                SeriesChemNamespace(df_out[c]).to_smiles(smiles_options=smiles_options).alias(c) for c in remaining
            )
        unwritable = [c for c, dtype in df_out.schema.items() if _is_object_backed(dtype)]
        if unwritable:
            raise TypeError(f"CSV cannot hold Object-backed column(s) {unwritable}; drop or convert them first")
        with atomic_path(filepath) as tmp:
            df_out.write_csv(tmp, **csv_kwargs)

    def write_parquet(
        self,
        filepath: str | Path,
        *,
        molecule_columns: Iterable[str] | None = None,
        **parquet_kwargs: Any,
    ) -> None:
        """Write to Parquet with molecule columns stored as ``Mol.ToBinary()`` (all properties), atomically.

        The file is not interchangeable with oepolars, which cannot read RDKit binary molecules. Parquet is the
        supported way to save rdpolars columns: pickling a frame or ``write_ipc`` does not round-trip them.

        :param molecule_columns: Columns to serialize; ``None`` means every MoleculeType column.
        :param parquet_kwargs: Passed to ``pl.DataFrame.write_parquet``.
        :raises KeyError: If a named column does not exist.
        :raises TypeError: If a named column is not MoleculeType.
        """
        if molecule_columns is None:
            mol_cols = [c for c in self._df.columns if isinstance(self._df.schema[c], MoleculeType)]
        else:
            mol_cols = list(molecule_columns)
            for col in mol_cols:
                self._require_molecule_column(col)
        df_out = self._df.clone()
        for col in mol_cols:
            df_out = df_out.with_columns(
                pl.Series(col, [mol_to_bytes(m) for m in df_out[col].to_list()], dtype=pl.Binary)
            )
        with atomic_path(filepath) as tmp:
            df_out.write_parquet(tmp, **parquet_kwargs)
