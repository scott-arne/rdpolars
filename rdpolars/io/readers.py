"""File readers for molecular data formats."""

import gzip
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, cast

import polars as pl
from rdkit import Chem, rdBase

from rdpolars._options import apply_options, require_none
from rdpolars.exceptions import FileError, UnsupportedFileFormat, UnsupportedOptionError
from rdpolars.types import MoleculeType
from rdpolars.types.molecule import MoleculeTypeInput, _clear_mol_title, _coerce_molecule, _normalize_molecule_type
from rdpolars.util import bytes_to_mol, format_from_path, is_gz

log = logging.getLogger("rdpolars")

FilePath = str | Path


def _validate_path(filepath: FilePath) -> Path:
    """Return *filepath* as a Path.

    :raises FileError: If the file does not exist.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileError(f"File not found: {filepath}")
    return path


def _open_binary(path: Path) -> IO[bytes]:
    return cast(IO[bytes], gzip.open(path, "rb")) if is_gz(path) else open(path, "rb")  # noqa: SIM115


def _molecule_title(mol: Chem.Mol) -> str:
    return mol.GetProp("_Name") if mol.HasProp("_Name") else ""


def _props_decode(mol: Chem.Mol) -> bool:
    """Return whether every property of a parsed SD record (title and SD tags) decodes as UTF-8.

    RDKit keeps the raw bytes and decodes them only when Python reads a property, so a record with
    a Latin-1 title would otherwise fail later, in the middle of building the frame.
    """
    try:
        for name in mol.GetPropNames(includePrivate=True):
            mol.GetProp(name)
    except UnicodeDecodeError:
        return False
    return True


def _read_sd_records(path: Path, reader_options: Mapping[str, Any] | None) -> Iterator[Chem.Mol]:
    """Yield the records of an SD file; unreadable records are skipped with a warning."""
    with _open_binary(path) as handle:
        supplier = Chem.ForwardSDMolSupplier(handle, **dict(reader_options or {}))
        index = 0
        while True:
            index += 1
            # The rdpolars warning below replaces RDKit's own parse error output, as in rdpandas.
            with rdBase.BlockLogs():
                try:
                    mol = next(supplier)
                except StopIteration:
                    return
            if mol is None:
                log.warning("Skipping unreadable SD record %d in %s", index, path)
                continue
            if not _props_decode(mol):
                log.warning("Skipping SD record %d in %s: its title or SD data is not UTF-8", index, path)
                continue
            yield mol


def _smiles_parser_params(
    reader_options: Mapping[str, Any] | None, *, cxsmiles: bool = False
) -> Chem.SmilesParserParams:
    """Build SMILES parser parameters that read a title, with *reader_options* applied.

    Built once per file, so an unknown option raises even when the file has no rows.

    :param cxsmiles: Whether CXSMILES extensions are read before *reader_options* apply.
    :raises TypeError: If *reader_options* names an attribute ``SmilesParserParams`` lacks.
    """
    params = Chem.SmilesParserParams()
    # The RDKit stubs mistype the SmilesParserParams attributes as SmilesParserParams.
    params.parseName = True  # type: ignore[assignment]
    params.allowCXSMILES = cxsmiles  # type: ignore[assignment]
    apply_options(params, reader_options, parameter="reader_options")
    return params


def _parse_smiles(text: str, params: Chem.SmilesParserParams) -> Chem.Mol | None:
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(text, params)


def _read_smiles_lines(path: Path, params: Chem.SmilesParserParams) -> Iterator[Chem.Mol]:
    """Yield the molecules of a SMILES file; unreadable or non-UTF-8 lines are skipped with a warning."""
    with _open_binary(path) as handle:
        for line_number, raw in enumerate(handle, start=1):
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                log.warning("Skipping line %d of %s: not UTF-8", line_number, path)
                continue
            if not line:
                continue
            mol = _parse_smiles(line, params)
            if mol is None:
                log.warning("Skipping unreadable SMILES on line %d of %s", line_number, path)
                continue
            yield mol


_READER_FORMATS = frozenset({"sdf", "smiles", "cxsmiles"})


def _reader_format(path: Path, default: str) -> str:
    """Return the format named by *path*'s extension (``.gz`` allowed), as ``oemolistream`` chooses it.

    Only ``sdf``, ``smiles`` and ``cxsmiles`` dispatch. An unrecognised extension, or one naming a
    format these readers do not parse (``pdb``, ``mol2``, ``inchi``, ``rdkit``, OpenEye formats),
    gives *default*.
    """
    try:
        name = format_from_path(path).name
    except (UnsupportedFileFormat, UnsupportedOptionError):
        return default
    return name if name in _READER_FORMATS else default


def _read_molecules(path: Path, fmt: str, reader_options: Mapping[str, Any] | None) -> Iterator[Chem.Mol]:
    """Return an iterator over the molecules of *path* read as *fmt*, with *reader_options* for that parser.

    SMILES parser parameters are built here, before the first line is read, so an unknown option
    raises even for an empty file.
    """
    if fmt == "sdf":
        return _read_sd_records(path, reader_options)
    return _read_smiles_lines(path, _smiles_parser_params(reader_options, cxsmiles=fmt == "cxsmiles"))


def _check_column_names(molecule_column: str, title_column: str | None, *, no_title: bool) -> None:
    """:raises ValueError: If the title column would replace the molecule column."""
    if not no_title and title_column is not None and title_column == molecule_column:
        raise ValueError(
            f"molecule_column and title_column are both {molecule_column!r}; the titles would replace the molecules"
        )


def _collect_sd_data(
    mol: Chem.Mol,
    sd_data_dict: dict[str, list[str | None]],
    molecule_count: int,
    usecols_set: set[str] | None,
) -> None:
    """Add *mol*'s public properties to *sd_data_dict*, backfilling missing values with None."""
    for tag in mol.GetPropNames():
        if usecols_set is not None and tag not in usecols_set:
            continue
        if tag not in sd_data_dict:
            sd_data_dict[tag] = [None] * (molecule_count - 1)
        sd_data_dict[tag].append(mol.GetProp(tag))
    for values in sd_data_dict.values():
        if len(values) < molecule_count:
            values.append(None)


def _rename_colliding_tags(tags: Iterable[str], generated: set[str]) -> dict[str, str]:
    """Map each SD tag named like a generated column to ``"<tag> (SD tag)"``, warning for each.

    The new name skips every generated column, tag and already chosen name, counting up as
    ``"<tag> (SD tag 2)"``, ``"<tag> (SD tag 3)"`` and so on, so no tag value replaces a column.
    """
    tags = list(tags)
    taken = generated | set(tags)
    renamed: dict[str, str] = {}
    for tag in tags:
        if tag not in generated:
            continue
        name, n = f"{tag} (SD tag)", 1
        while name in taken:
            n += 1
            name = f"{tag} (SD tag {n})"
        taken.add(name)
        renamed[tag] = name
        log.warning("SD tag '%s' collides with the generated column '%s'; its values are in column '%s'",
                    tag, tag, name)
    return renamed


def _redundant_tag(values: Sequence[str | None], generated: Sequence[Any]) -> bool:
    """Whether an SD tag adds nothing to the generated column of the same name.

    :param values: The SD tag values, with None for a record without the tag.
    :param generated: The generated column values.
    :returns: True when every tag value is empty or the tag equals the generated column row by row.
    """
    tag = ["" if value is None else str(value) for value in values]
    return all(value == "" for value in tag) or tag == ["" if value is None else str(value) for value in generated]


def _build_molecule_dataframe(
    molecules: list[Chem.Mol | None],
    titles: list[str] | None,
    sd_data_dict: dict[str, list[str | None]],
    molecule_column: str,
    title_column: str | None,
    numeric_columns: Iterable[str] | None,
    usecols: Iterable[str] | None = None,
) -> pl.DataFrame:
    """Build a frame from molecules, titles and SD data, casting *numeric_columns* to Float64.

    An SD tag named like a generated column is dropped when it is empty or equals that column, unless
    *usecols* or *numeric_columns* name it: those options follow a renamed tag, so dropping it would retarget
    the generated column. Other SD tags that collide with the molecule or title column are renamed (see
    :func:`_rename_colliding_tags`); *numeric_columns* naming such a tag follows it to its new column.

    :raises KeyError: If *numeric_columns* names the molecule column.
    """
    data: dict[str, pl.Series] = {molecule_column: pl.Series(molecules, dtype=MoleculeType())}
    if titles is not None and title_column is not None:
        data[title_column] = pl.Series(titles, dtype=pl.String)
    numeric_columns = list(numeric_columns or ())  # may be a one-shot iterable, used twice below
    named = set(usecols or ()) | set(numeric_columns)
    sd_data_dict = {
        tag: values for tag, values in sd_data_dict.items()
        if tag in named or tag not in data or not _redundant_tag(values, data[tag].to_list())
    }
    renamed = _rename_colliding_tags(sd_data_dict, set(data))
    for tag, values in sd_data_dict.items():
        data[renamed.get(tag, tag)] = pl.Series(values, dtype=pl.String)
    numeric = [renamed.get(col, col) for col in numeric_columns]
    if molecule_column in numeric:
        raise KeyError(f"Cannot make molecule column {molecule_column} numeric")
    df = pl.DataFrame(data)
    for col in numeric:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Float64, strict=False))
    return df


def _store(mol: Chem.Mol, molecule_type: MoleculeTypeInput, *, no_title: bool) -> Chem.Mol:
    """Prepare a freshly parsed molecule (owned by the reader, so no copy is needed) for storage."""
    stored = _coerce_molecule(mol, molecule_type)
    if no_title:
        _clear_mol_title(stored)
    return stored


def read_sdf(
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
) -> pl.DataFrame:
    """Read molecules from an SDF file (optionally gzipped) into a DataFrame.

    Records RDKit cannot parse, or whose title or SD data is not UTF-8, are skipped with a warning.
    The molecule and title columns take precedence over SD tags of the same name: such a tag is kept
    in the column ``"<tag> (SD tag)"`` (or ``"<tag> (SD tag 2)"`` and so on when that name is taken)
    with a warning, unless it is empty or equal to the generated column, when it is dropped.
    *usecols* and *numeric_columns* name a renamed tag by its own name.

    As oepolars's ``oemolistream`` does, the extension chooses the format: a SMILES extension
    (``.smi``, ``.smiles``, ``.ism``, ``.can``, ``.cxsmiles``, each optionally ``.gz``) is read as in
    :func:`read_smi`, with *reader_options* going to ``SmilesParserParams``. SMILES molecules carry
    no SD data, so *sd_data*, *usecols* and *numeric_columns* then add no columns. Any other
    extension, including ``.pdb`` and ``.mol2``, which RDKit has no multi-record reader for, is read
    as SDF.

    :param filepath: Path to the SDF file.
    :param flavor: Must be ``None``; use *reader_options*.
    :param molecule_column: Name for the molecule column.
    :param title_column: Name for the title column, or None to skip.
    :param sd_data: Whether to read SD tags as columns.
    :param usecols: SD tags to read (None = all).
    :param numeric_columns: SD tag columns to cast to Float64 (invalid values become null).
    :param molecule_type: Molecule class to produce.
    :param no_title: Do not read titles; there is no title column and ``_Name`` is cleared on the
        stored molecules.
    :param reader_options: Keyword arguments for ``Chem.ForwardSDMolSupplier``, or
        ``Chem.SmilesParserParams`` attributes for a SMILES file.
    :returns: DataFrame with the molecule column, titles and SD data.
    :raises FileError: If the file does not exist.
    :raises UnsupportedOptionError: If *flavor* is not ``None``.
    :raises ValueError: If *molecule_column* equals *title_column* and titles are read.
    :raises KeyError: If *numeric_columns* names the molecule column.
    """
    require_none("flavor", flavor, instead="reader_options")
    _check_column_names(molecule_column, title_column, no_title=no_title)
    path = _validate_path(filepath)
    usecols_set = set(usecols) if usecols is not None else None
    normalized_molecule_type = _normalize_molecule_type(molecule_type)

    molecules: list[Chem.Mol | None] = []
    titles: list[str] | None = None if no_title else []
    sd_data_dict: dict[str, list[str | None]] = {}

    for mol in _read_molecules(path, _reader_format(path, "sdf"), reader_options):
        title = _molecule_title(mol)
        molecules.append(_store(mol, normalized_molecule_type, no_title=no_title))
        if titles is not None:
            titles.append(title)
        if sd_data:
            _collect_sd_data(mol, sd_data_dict, len(molecules), usecols_set)

    log.debug("Read %d molecules from %s", len(molecules), filepath)
    return _build_molecule_dataframe(
        molecules, titles, sd_data_dict, molecule_column, title_column, numeric_columns, usecols_set)


def read_smi(
    filepath: FilePath,
    *,
    molecule_column: str = "Molecule",
    title_column: str | None = "Title",
    molecule_type: MoleculeTypeInput = None,
    no_title: bool = False,
    reader_options: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Read a SMILES file (``SMILES [whitespace] [title]`` per line, optionally gzipped).

    RDKit reads the title from each line (``SmilesParserParams.parseName``), so CXSMILES
    extensions enabled through *reader_options* are not taken as part of it. Lines RDKit cannot
    parse, or that are not UTF-8, are skipped with a warning.

    As oepolars's ``oemolistream`` does, the extension chooses the format: ``.cxsmiles`` turns on
    CXSMILES parsing (``allowCXSMILES``), and an SD extension (``.sdf``, ``.sd``, ``.mol``, each
    optionally ``.gz``) is read as in :func:`read_sdf`, with *reader_options* going to
    ``Chem.ForwardSDMolSupplier``. As in oepolars, the SD tags then stay on the molecules but do not
    become columns. Any other extension, including ``.pdb`` and ``.mol2``, is read as SMILES.

    :param filepath: Path to the SMILES file.
    :param molecule_column: Name for the molecule column.
    :param title_column: Name for the title column, or None to skip.
    :param molecule_type: Molecule class to produce.
    :param no_title: Do not read titles; there is no title column and ``_Name`` is cleared.
    :param reader_options: ``Chem.SmilesParserParams`` attributes, or keyword arguments for
        ``Chem.ForwardSDMolSupplier`` for an SD file.
    :returns: DataFrame with the molecule column and optional titles.
    :raises FileError: If the file does not exist.
    :raises TypeError: If *reader_options* names an unknown parser attribute.
    :raises ValueError: If *molecule_column* equals *title_column* and titles are read.
    """
    _check_column_names(molecule_column, title_column, no_title=no_title)
    path = _validate_path(filepath)
    normalized_molecule_type = _normalize_molecule_type(molecule_type)
    molecules: list[Chem.Mol | None] = []
    titles: list[str] | None = None if no_title else []

    for mol in _read_molecules(path, _reader_format(path, "smiles"), reader_options):
        title = _molecule_title(mol)
        molecules.append(_store(mol, normalized_molecule_type, no_title=no_title))
        if titles is not None:
            titles.append(title)

    log.debug("Read %d molecules from %s", len(molecules), filepath)
    return _build_molecule_dataframe(molecules, titles, {}, molecule_column, title_column, None)


def read_molecule_csv(
    filepath: FilePath,
    *,
    smiles_column: str,
    molecule_column: str = "Molecule",
    drop_smiles: bool = True,
    molecule_type: MoleculeTypeInput = None,
    no_title: bool = False,
    reader_options: Mapping[str, Any] | None = None,
    **csv_kwargs: Any,
) -> pl.DataFrame:
    """Read a CSV with ``pl.read_csv`` and convert a SMILES column to molecules.

    Unparsable SMILES give null molecules, with a warning.

    :param filepath: Path to the CSV file.
    :param smiles_column: Name of the column holding SMILES strings.
    :param molecule_column: Name for the new molecule column.
    :param drop_smiles: Remove the SMILES column.
    :param molecule_type: Molecule class to produce.
    :param no_title: Clear ``_Name`` on the molecules.
    :param reader_options: ``Chem.SmilesParserParams`` attributes.
    :param csv_kwargs: Passed to ``pl.read_csv``.
    :returns: DataFrame with the molecule column and the other CSV columns.
    :raises FileError: If the file does not exist.
    :raises TypeError: If *reader_options* names an unknown parser attribute.
    """
    path = _validate_path(filepath)
    normalized_molecule_type = _normalize_molecule_type(molecule_type)
    params = _smiles_parser_params(reader_options)
    df = pl.read_csv(path, **csv_kwargs)

    molecules: list[Chem.Mol | None] = []
    for smiles in df[smiles_column].to_list():
        mol = None if smiles is None else _parse_smiles(smiles.strip(), params)
        if smiles is not None and mol is None:
            log.warning("Failed to parse SMILES: %s", smiles)
        molecules.append(None if mol is None else _store(mol, normalized_molecule_type, no_title=no_title))

    df = df.with_columns(pl.Series(molecule_column, molecules, dtype=MoleculeType()))
    if drop_smiles and smiles_column in df.columns and smiles_column != molecule_column:
        df = df.drop(smiles_column)
    log.debug("Read %d rows from %s", len(df), filepath)
    return df


def read_parquet(
    filepath: FilePath,
    *,
    molecule_columns: Iterable[str] | None = None,
    **parquet_kwargs: Any,
) -> pl.DataFrame:
    """Read a Parquet file written by ``df.chem.write_parquet()`` and rebuild molecule columns.

    The files are not interchangeable with oepolars: molecules are RDKit binary, which oepolars cannot read, and
    Parquet files written by oepolars cannot be read here.

    :param filepath: Path to the Parquet file.
    :param molecule_columns: Binary columns holding ``Mol.ToBinary()`` data. Required, because
        Binary columns that were molecules cannot be detected; pass ``[]`` to convert none.
    :param parquet_kwargs: Passed to ``pl.read_parquet``.
    :returns: DataFrame with the named columns as molecule columns.
    :raises ValueError: If *molecule_columns* is None.
    :raises KeyError: If a named column is missing.
    :raises FileError: If the file does not exist.
    """
    if molecule_columns is None:
        raise ValueError(
            "molecule_columns must be specified. Cannot auto-detect which Binary columns were "
            "originally molecules. Pass an empty list if no columns should be converted."
        )
    path = _validate_path(filepath)
    df = pl.read_parquet(path, **parquet_kwargs)
    for col in list(molecule_columns):
        if col not in df.columns:
            raise KeyError(f"Column not found: {col}")
        molecules = [bytes_to_mol(data) for data in df[col].to_list()]
        df = df.with_columns(pl.Series(col, molecules, dtype=MoleculeType()))
    return df
