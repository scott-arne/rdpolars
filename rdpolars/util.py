"""Utility functions for rdpolars: file formats and molecule serialization."""

import base64
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdkit import Chem, rdBase

from rdpolars._options import apply_options
from rdpolars.exceptions import UnsupportedFileFormat, UnsupportedOptionError

log = logging.getLogger("rdpolars")


@dataclass(frozen=True)
class FileFormat:
    """A resolved molecule format: one of the names in ``FORMAT_MAP``'s values, and compression."""

    name: str
    gzip: bool


FORMAT_MAP: dict[str, str] = {
    "smiles": "smiles",
    "smi": "smiles",
    "ism": "smiles",
    "can": "smiles",
    "cxsmiles": "cxsmiles",
    "sdf": "sdf",
    "sd": "sdf",
    "mol": "sdf",
    "mol2": "mol2",
    "pdb": "pdb",
    "inchi": "inchi",
    "rdkit": "rdkit",
}
OPENEYE_ONLY_FORMATS = frozenset({"oeb", "oez", "oedb", "oedu"})
READ_ONLY_FORMATS = frozenset({"mol2"})


def get_format(fmt: str | None, gzip: bool = False) -> FileFormat:
    """Resolve a format name or file extension.

    :param fmt: Format name or extension (with or without a leading dot); ``None`` means SMILES.
    :param gzip: Whether the data is gzip-compressed.
    :returns: The resolved format.
    :raises UnsupportedOptionError: For OpenEye-only formats and integer constants (F4 rule 3).
    :raises UnsupportedFileFormat: For unknown names.
    """
    if fmt is None:
        return FileFormat("smiles", gzip)
    if not isinstance(fmt, str):
        raise UnsupportedOptionError(
            "molecule_format",
            fmt,
            instead="a format name such as 'sdf' or 'smiles'",
            reason="OpenEye format constants are not accepted",
        )
    key = fmt.strip().lower().lstrip(".")
    if key in OPENEYE_ONLY_FORMATS:
        raise UnsupportedOptionError(
            "molecule_format",
            fmt,
            instead="'rdkit'" if key in ("oeb", "oez") else None,
            reason=f"{key} is an OpenEye format",
        )
    if key not in FORMAT_MAP:
        raise UnsupportedFileFormat(f"Unsupported molecule format: {fmt}")
    return FileFormat(FORMAT_MAP[key], gzip)


def is_gz(filepath: str | Path) -> bool:
    """Return whether *filepath* ends in ``.gz`` or ``.gzip``."""
    suffixes = [s.lower() for s in Path(filepath).suffixes]
    return ".gz" in suffixes or ".gzip" in suffixes


def format_from_path(path: str | Path) -> FileFormat:
    """Resolve the format of a file from its extension, honouring a trailing ``.gz``.

    :raises UnsupportedFileFormat: If the path has no recognised molecule extension.
    """
    suffixes = [s.lower() for s in Path(path).suffixes]
    gz = bool(suffixes) and suffixes[-1] in (".gz", ".gzip")
    if gz:
        suffixes = suffixes[:-1]
    if not suffixes:
        raise UnsupportedFileFormat(f"Cannot determine the molecule format of {path}")
    return get_format(suffixes[-1], gzip=gz)


def mol_to_bytes(mol: Chem.Mol | None) -> bytes | None:
    """Serialize a molecule with ``Mol.ToBinary`` keeping every property, private ones included."""
    if mol is None:
        return None
    return bytes(mol.ToBinary(Chem.PropertyPickleOptions.AllProps))


def bytes_to_mol(data: bytes | None) -> Chem.Mol | None:
    """Deserialize ``mol_to_bytes`` output; ``None``, empty or unreadable data gives ``None``."""
    if not data:
        return None
    try:
        # The RDKit stubs type the pickle argument as str, but the constructor takes the bytes from ToBinary().
        return Chem.Mol(data)  # type: ignore[call-overload]
    except RuntimeError:
        log.warning("Failed to read a molecule from RDKit binary data")
        return None


def _resolve(fmt: FileFormat | str | None) -> FileFormat:
    return fmt if isinstance(fmt, FileFormat) else get_format(fmt)


def _parse_sdf_record(text: str, options: Mapping[str, Any]) -> Chem.Mol | None:
    # SDMolSupplier, unlike MolFromMolBlock, turns SD tags into molecule properties (as rdpandas does).
    supplier = Chem.SDMolSupplier()
    supplier.SetData(text, **options)
    return next(iter(supplier), None) if len(supplier) else None


def parse_molecule(
    value: str | bytes,
    fmt: FileFormat | str | None,
    *,
    reader_options: Mapping[str, Any] | None = None,
) -> Chem.Mol | None:
    """Parse one molecule from text or bytes.

    :param value: Molecule text, or bytes (UTF-8 text, or RDKit binary for the ``rdkit`` format).
    :param fmt: Format; ``None`` means SMILES. ``rdkit`` strings are base64.
    :param reader_options: SMILES formats: ``SmilesParserParams`` attributes; ``sdf``: keyword
        arguments of ``SDMolSupplier.SetData``; other formats: keyword arguments of the RDKit block parser.
    :returns: The molecule, or ``None`` when it does not decode or parse.
    """
    name = _resolve(fmt).name
    if name == "rdkit":
        if isinstance(value, bytes):
            return bytes_to_mol(value)
        try:
            # validate=True: the default silently drops non-alphabet characters, so corrupt text could still decode.
            return bytes_to_mol(base64.b64decode(value, validate=True))
        except ValueError:  # binascii.Error, or non-ASCII text
            log.warning("Failed to read a molecule from rdkit input: not base64")
            return None
    try:
        text = value.decode("utf-8") if isinstance(value, bytes) else value
    except UnicodeDecodeError:
        log.warning("Failed to read a molecule from %s input: not UTF-8", name)
        return None
    options = dict(reader_options or {})
    mol: Chem.Mol | None
    # The rdpolars warning below replaces RDKit's own parse error output, as in rdpandas.
    with rdBase.BlockLogs():
        if name in ("smiles", "cxsmiles"):
            params = Chem.SmilesParserParams()
            # The RDKit stubs mistype the SmilesParserParams attributes as SmilesParserParams.
            params.allowCXSMILES = name == "cxsmiles"  # type: ignore[assignment]
            apply_options(params, options, parameter="reader_options")
            mol = Chem.MolFromSmiles(text.strip(), params)
        elif name == "sdf":
            mol = _parse_sdf_record(text, options)
        elif name == "mol2":
            mol = Chem.MolFromMol2Block(text, **options)
        elif name == "pdb":
            mol = Chem.MolFromPDBBlock(text, **options)
        else:
            mol = Chem.MolFromInchi(text.strip(), **options)
    if mol is None:
        log.warning("Failed to read a molecule from %s input", name)
    return mol


def molecule_to_string(
    mol: Chem.Mol,
    fmt: FileFormat | str,
    *,
    writer_options: Mapping[str, Any] | None = None,
) -> str:
    """Write one molecule as text.

    :param writer_options: Keyword arguments of the RDKit writer function for the format.
    :raises UnsupportedFileFormat: For read-only formats (``mol2``).
    """
    name = _resolve(fmt).name
    if name in READ_ONLY_FORMATS:
        raise UnsupportedFileFormat(f"RDKit cannot write {name}")
    options = dict(writer_options or {})
    if name == "smiles":
        return str(Chem.MolToSmiles(mol, **options))
    if name == "cxsmiles":
        return str(Chem.MolToCXSmiles(mol, **options))
    if name == "sdf":
        return str(Chem.MolToMolBlock(mol, **options))
    if name == "pdb":
        return str(Chem.MolToPDBBlock(mol, **options))
    if name == "inchi":
        return str(Chem.MolToInchi(mol, **options))
    data = mol_to_bytes(mol)
    assert data is not None
    return base64.b64encode(data).decode("ascii")
