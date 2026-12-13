"""Molecule file writers used by the DataFrame namespace."""

import contextlib
import gzip
import io
import logging
import os
import re
import secrets
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import IO, Any

from rdkit import Chem, rdBase

from rdpolars.exceptions import UnsupportedFileFormat
from rdpolars.util import FORMAT_MAP, OPENEYE_ONLY_FORMATS, FileFormat, molecule_to_string

log = logging.getLogger("rdpolars")

WRITABLE_FORMATS: tuple[str, ...] = ("sdf", "smiles", "cxsmiles", "pdb", "inchi")

# SDWriter cannot take MolToMolBlock keywords, so the SD writer_options are its settings under the MolToMolBlock
# names where one exists; confId is applied per write.
_SD_WRITER_SETTERS: dict[str, str] = {"forceV3000": "SetForceV3000", "kekulize": "SetKekulize", "props": "SetProps"}
_SD_WRITE_OPTIONS = frozenset({"confId"})

# The line boundaries of str.splitlines; any of them in a title would split a SMILES line or an SD header.
_LINE_SEPARATORS = re.compile("[\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029]+")

# One molecule per line; an empty molecule would write an empty or title-only line.
_LINE_FORMATS = frozenset({"smiles", "cxsmiles", "inchi"})


def resolve_output_format(filepath: str | Path, default_format: str) -> FileFormat:
    """Choose the output format from the file extension, as ``oemolostream`` does for oepolars.

    :param filepath: Output path; a trailing ``.gz`` or ``.gzip`` compresses the output.
    :param default_format: Format used when the extension is missing or unknown.
    :returns: The format to write.
    :raises UnsupportedFileFormat: For OpenEye-only and read-only formats.
    """
    suffixes = [s.lower().lstrip(".") for s in Path(filepath).suffixes]
    gz = bool(suffixes) and suffixes[-1] in ("gz", "gzip")
    if gz:
        suffixes = suffixes[:-1]
    ext = suffixes[-1] if suffixes else ""
    if ext in OPENEYE_ONLY_FORMATS:
        raise UnsupportedFileFormat(f"{ext} is an OpenEye format; rdpolars cannot write it")
    name = FORMAT_MAP.get(ext, default_format)
    if name not in WRITABLE_FORMATS:
        raise UnsupportedFileFormat(f"rdpolars cannot write {name} files")
    return FileFormat(name, gz)


@contextlib.contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Give a temporary path to write in place of *path*, moved onto *path* when the block succeeds.

    The temporary file has the destination's own name, in a new hidden directory next to it, so anything that reads
    the name (a gzip header, polars' extension check) sees the destination's. The caller creates the file, so it gets
    the mode of a direct write. On any error the temporary file and directory are removed and *path* is left as it
    was (or absent). The directory is private (0700), whatever the umask, so other local users cannot read the data
    while it is being written. A symlink destination replaces the file it points to, and an existing file's
    permission bits are kept; ownership and other hard links are not.

    :param path: Destination path.
    :raises FileExistsError: If no unused temporary directory name is found.
    """
    target = Path(os.path.realpath(path))
    for _ in range(100):
        tmp_dir = target.with_name(f".{target.name}.{secrets.token_hex(6)}.tmp")
        try:
            tmp_dir.mkdir(mode=0o700)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"Could not create a temporary directory next to {target}")
    tmp = tmp_dir / target.name
    try:
        yield tmp
        if target.exists():
            shutil.copymode(target, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
        tmp_dir.rmdir()


@contextlib.contextmanager
def _atomic_text_output(path: Path, compress: bool) -> Iterator[IO[str]]:
    """Open a temporary file for UTF-8 text in place of *path*; see :func:`atomic_path`."""
    with atomic_path(path) as tmp:
        if compress:
            with gzip.open(tmp, "wt", encoding="utf-8") as handle:
                yield handle
        else:
            with open(tmp, "w", encoding="utf-8") as handle:
                yield handle


def _configure_sd_writer(writer: Chem.SDWriter, options: Mapping[str, Any]) -> None:
    for key, value in options.items():
        if key in _SD_WRITE_OPTIONS:
            continue
        setter = _SD_WRITER_SETTERS.get(key)
        if setter is None:
            known = ", ".join([*_SD_WRITER_SETTERS, *_SD_WRITE_OPTIONS])
            raise TypeError(f"writer_options has no SD option {key!r} (known: {known})")
        try:
            getattr(writer, setter)(value)
        except (TypeError, ValueError) as err:
            raise TypeError(f"writer_options has an invalid value for {key!r}: {value!r}") from err


def _text_writer(name: str, options: Mapping[str, Any]) -> Callable[[Chem.Mol], str]:
    fmt = FileFormat(name, False)

    def write(mol: Chem.Mol) -> str:
        return molecule_to_string(mol, fmt, writer_options=options)

    return write


def _check_writer_options(fmt: FileFormat, options: Mapping[str, Any]) -> None:
    """Reject bad *options* before the destination is touched or any row is read.

    :raises TypeError: For an unknown option or an invalid value.
    """
    if fmt.name == "sdf":
        _configure_sd_writer(Chem.SDWriter(io.StringIO()), options)
        conf_id = options.get("confId", -1)
        if not isinstance(conf_id, int) or isinstance(conf_id, bool):
            raise TypeError(f"writer_options has an invalid value for 'confId': {conf_id!r}")
        return
    try:
        # An empty molecule has nothing to write, so this checks the keywords and their types.
        with rdBase.BlockLogs():
            _text_writer(fmt.name, options)(Chem.Mol())
    except TypeError as err:
        raise TypeError(f"writer_options does not fit the {fmt.name} writer: {err}") from err
    except (ValueError, RuntimeError):
        # A value checked against the molecule (MolToPDBBlock's confId, say) fails on the empty one; a real
        # molecule may take it.
        pass


def _write_sd_records(writer: Chem.SDWriter, mol: Chem.Mol, options: Mapping[str, Any]) -> None:
    """One SD record per conformer, as ``OEWriteMolecule`` does for a multi-conformer ``OEMol``."""
    if "confId" in options:
        writer.write(mol, confId=options["confId"])
    elif mol.GetNumConformers() > 1:
        for conformer in mol.GetConformers():
            writer.write(mol, confId=conformer.GetId())
    else:
        writer.write(mol)


def write_molecules(
    filepath: str | Path,
    mols: Iterable[Chem.Mol],
    *,
    default_format: str,
    writer_options: Mapping[str, Any] | None = None,
) -> None:
    """Write molecules to *filepath* in the format chosen by :func:`resolve_output_format`.

    The file is written atomically (see :func:`atomic_path`). Titles are written with each run of line separators
    replaced by one space, on a copy, and one warning names the number of titles changed. Values that are not
    molecules are skipped; SMILES, CXSMILES and InChI output also skips empty molecules, with one warning.

    :param filepath: Output path.
    :param mols: Molecules to write; they are not modified.
    :param default_format: Format for paths without a recognised extension.
    :param writer_options: SDF: ``SDWriter`` settings ``forceV3000``, ``kekulize`` and ``props``, and ``confId`` to
        write one conformer. Other formats: keyword arguments of ``MolToSmiles``, ``MolToCXSmiles``,
        ``MolToPDBBlock`` or ``MolToInchi``.
    :raises UnsupportedFileFormat: For formats rdpolars cannot write.
    :raises TypeError: For writer options the format's writer does not take.
    """
    path = Path(filepath)
    fmt = resolve_output_format(path, default_format)
    options = dict(writer_options or {})
    _check_writer_options(fmt, options)
    changed_titles = 0
    skipped = 0
    with contextlib.ExitStack() as stack:
        handle = stack.enter_context(_atomic_text_output(path, fmt.gzip))
        sd_writer: Chem.SDWriter | None = None
        if fmt.name == "sdf":
            # Entered after the file, so the writer flushes and closes before the file does, on error too.
            sd_writer = stack.enter_context(Chem.SDWriter(handle))
            _configure_sd_writer(sd_writer, options)
        to_text = _text_writer(fmt.name, options)
        for mol in mols:
            if not isinstance(mol, Chem.Mol):
                continue
            if fmt.name in _LINE_FORMATS and mol.GetNumAtoms() == 0:
                skipped += 1
                continue
            title = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
            title, replaced = _LINE_SEPARATORS.subn(" ", title)
            if replaced:
                changed_titles += 1
                mol = Chem.Mol(mol)
                mol.SetProp("_Name", title)
            if sd_writer is not None:
                _write_sd_records(sd_writer, mol, options)
            elif fmt.name in ("smiles", "cxsmiles"):
                text = to_text(mol)
                handle.write(f"{text} {title}\n" if title else f"{text}\n")
            elif fmt.name == "pdb":
                handle.write(to_text(mol))
            else:
                handle.write(to_text(mol) + "\n")
    if changed_titles:
        log.warning("Replaced line separators with spaces in %d title(s) written to %s", changed_titles, path)
    if skipped:
        log.warning("Skipped %d empty molecule(s) writing %s to %s", skipped, fmt.name, path)
