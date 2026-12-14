"""Series namespace for RDKit chemistry operations, reached through the shared ``.chem`` accessor."""

import copy
import functools
import logging
import math
import weakref
from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.DataStructs import ExplicitBitVect

from rdpolars._options import is_openeye_object, require_false, require_none
from rdpolars.exceptions import InvalidSMARTS
from rdpolars.fingerprint import (
    fpdist,
    jaccard_distance,
    make_fingerprints,
    make_numpy_fingerprints,
    tanimoto_similarity,
    to_hex_string,
    to_numpy_fp,
)
from rdpolars.types import DisplayType, FingerprintType, MoleculeType, QueryType
from rdpolars.types.display import _copy_display
from rdpolars.types.molecule import (
    MoleculeTypeInput,
    _clear_mol_title,
    _coerce_molecule,
    _copy_molecule,
    _normalize_molecule_type,
)
from rdpolars.types.query import QueryFormat, QueryFormatInput, _coerce_query, _copy_query, _normalize_query_format
from rdpolars.util import FileFormat, get_format, parse_molecule

log = logging.getLogger("rdpolars")


class _SeriesMetadata:
    """Per-Series metadata keyed by ``id()``, held only while the Series is alive.

    oepolars keeps a plain ``dict[int, dict]`` for the life of the process, which leaks and hands a
    new Series stale metadata when Python reuses a freed object's id. Each entry here stores a weak
    reference that removes the entry when the Series is collected, and every lookup checks identity.
    """

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ref[pl.Series], dict[str, Any]]] = {}

    def get(self, series: pl.Series) -> dict[str, Any] | None:
        entry = self._entries.get(id(series))
        if entry is None or entry[0]() is not series:
            return None
        return entry[1]

    def set(self, series: pl.Series, metadata: dict[str, Any]) -> None:
        key = id(series)
        self._entries[key] = (weakref.ref(series, functools.partial(self._discard, key)), metadata)

    def setdefault(self, series: pl.Series) -> dict[str, Any]:
        found = self.get(series)
        if found is None:
            found = {}
            self.set(series, found)
        return found

    def _discard(self, key: int, ref: weakref.ref[pl.Series]) -> None:
        entry = self._entries.get(key)
        if entry is not None and entry[0] is ref:
            del self._entries[key]

    def __len__(self) -> int:
        return len(self._entries)


# A Series keeps its metadata across calls because the dispatcher passes the same object through.
_series_metadata = _SeriesMetadata()


def _is_missing_value(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _is_valid_mol(value: object) -> bool:
    """An RDKit molecule is valid when it is present and has atoms (OpenEye's IsValid rule)."""
    return isinstance(value, Chem.Mol) and value.GetNumAtoms() > 0


def _parse_molecule_value(
    value: object,
    *,
    fmt: FileFormat,
    molecule_type: MoleculeTypeInput,
    no_title: bool,
    reader_options: Mapping[str, Any] | None,
) -> Chem.Mol | None:
    """Parse or copy one scalar into molecule storage."""
    if _is_missing_value(value):
        return None
    if isinstance(value, Chem.Mol):
        if molecule_type is None and not no_title:
            return value
        return _copy_molecule(value, molecule_type, no_title=no_title)
    if is_openeye_object(value):
        raise TypeError(f"rdpolars cannot store OpenEye objects ({type(value).__name__})")
    if isinstance(value, str | bytes):
        mol = parse_molecule(value, fmt, reader_options=reader_options)
        if mol is None:
            return None
        mol = _coerce_molecule(mol, molecule_type)
        if no_title:
            _clear_mol_title(mol)
        return mol
    raise TypeError(f"Cannot create a molecule from {type(value).__name__}")


def _copy_fingerprint(fp: ExplicitBitVect) -> ExplicitBitVect:
    """Copy a bit vector; ``ExplicitBitVect`` has no copy constructor, so rebuild it from its binary form."""
    return ExplicitBitVect(fp.ToBinary())


def _prepare_pattern(pattern: object) -> Chem.Mol:
    """Turn a SMARTS string or RDKit molecule into a query molecule.

    :raises InvalidSMARTS: If the SMARTS does not parse.
    :raises TypeError: For OpenEye objects and other types.
    """
    if isinstance(pattern, str):
        query = Chem.MolFromSmarts(pattern)
        if query is None:
            raise InvalidSMARTS(f"Invalid SMARTS pattern: {pattern}")
        return query
    if isinstance(pattern, Chem.Mol):
        return pattern
    if is_openeye_object(pattern):
        raise TypeError(
            f"rdpolars cannot search with OpenEye objects ({type(pattern).__name__}); pass a SMARTS string or a Chem.Mol"
        )
    raise TypeError(f"Unsupported pattern type: {type(pattern).__name__}")


class SeriesChemNamespace:
    """RDKit chemistry operations on a Polars Series, reached as ``series.chem.*``."""

    def __init__(self, series: pl.Series) -> None:
        self._series = series

    # ------------------------------------------------------------------ helpers

    def _require(self, method: str, *types: type) -> None:
        if not isinstance(self._series.dtype, types):
            names = ", ".join(t.__name__ for t in types)
            raise TypeError(f"{method}() requires {names}, got {self._series.dtype}")

    def _with_metadata_of(self, new_series: pl.Series) -> pl.Series:
        source = _series_metadata.get(self._series)
        if source is not None:
            _series_metadata.set(new_series, copy.deepcopy(source))
        return new_series

    # ------------------------------------------------------------------ metadata

    @property
    def metadata(self) -> dict[str, Any]:
        """Per-Series metadata dictionary, created on first access."""
        return _series_metadata.setdefault(self._series)

    @property
    def token(self) -> str | None:
        """The per-column token from the dtype metadata, or ``None``."""
        return getattr(self._series.dtype, "token", None)

    # ------------------------------------------------------------------ copies

    def deepcopy(self) -> pl.Series:
        """Copy every object and the metadata, keeping the token.

        :raises TypeError: For dtypes other than the four rdpolars types.
        """
        dtype = self._series.dtype
        values = self._series.to_list()
        if isinstance(dtype, MoleculeType):
            copied: list[Any] = [None if v is None else _copy_molecule(v) for v in values]
        elif isinstance(dtype, QueryType):
            copied = [None if v is None else _copy_query(v) for v in values]
        elif isinstance(dtype, DisplayType):
            copied = [_copy_display(v) for v in values]
        elif isinstance(dtype, FingerprintType):
            copied = [None if v is None else _copy_fingerprint(v) for v in values]
        else:
            raise TypeError(
                f"deepcopy() requires MoleculeType, QueryType, DisplayType, or FingerprintType, got {dtype}"
            )
        new_series = pl.Series(self._series.name, copied, dtype=type(dtype)(dtype.token))
        return self._with_metadata_of(new_series)

    def copy_molecules(self) -> pl.Series:
        """Copy every molecule, keeping the token.

        :raises TypeError: If the Series is not MoleculeType.
        """
        self._require("copy_molecules", MoleculeType)
        copied = [None if m is None else _copy_molecule(m) for m in self._series.to_list()]
        return pl.Series(self._series.name, copied, dtype=MoleculeType(self.token))

    # ------------------------------------------------------------------ conversion

    def as_molecule(
        self,
        molecule_format: str | None = None,
        molecule_type: MoleculeTypeInput = None,
        *,
        no_title: bool = False,
        reader_options: Mapping[str, Any] | None = None,
    ) -> pl.Series:
        """Convert this Series to molecules.

        :param molecule_format: Format name for string or bytes values; ``None`` means SMILES.
        :param molecule_type: Molecule class to produce.
        :param no_title: Clear ``_Name`` on the returned values.
        :param reader_options: Parser options (see :func:`rdpolars.util.parse_molecule`).
        :returns: MoleculeType Series; a MoleculeType input with no changes requested is returned as is.
        :raises UnsupportedOptionError: For OpenEye format names or integer constants, or OpenEye molecule types.
        :raises ValueError: For unknown molecule type selectors.
        """
        # Validated before any early return so the contract does not depend on the row contents. ``None`` stays
        # ``None`` because it alone means "no change requested"; an explicit "default" still copies.
        fmt = get_format(molecule_format)
        kind = None if molecule_type is None else _normalize_molecule_type(molecule_type)
        if isinstance(self._series.dtype, MoleculeType) and kind is None and not no_title:
            return self._series
        molecules = [
            _parse_molecule_value(value, fmt=fmt, molecule_type=kind, no_title=no_title, reader_options=reader_options)
            for value in self._series.to_list()
        ]
        token = self.token if isinstance(self._series.dtype, MoleculeType) else None
        return pl.Series(self._series.name, molecules, dtype=MoleculeType(token))

    def as_query(self, query_format: QueryFormatInput = QueryFormat.SMARTS, *, no_title: bool = False) -> pl.Series:
        """Convert this Series to query molecules.

        :raises UnsupportedOptionError: For ``SMIRKS``.
        :raises ValueError: For unknown format selectors, including integer constants.
        """
        # Validated before any early return so the contract does not depend on the row contents.
        query_format = _normalize_query_format(query_format)
        if isinstance(self._series.dtype, QueryType) and not no_title:
            return self._series

        def convert(value: object) -> Chem.Mol | None:
            query = _coerce_query(value, query_format)
            if query is None:
                return None
            return _copy_query(query, no_title=True) if no_title else query

        token = self.token if isinstance(self._series.dtype, QueryType) else None
        return pl.Series(self._series.name, [convert(v) for v in self._series.to_list()], dtype=QueryType(token))

    def is_valid(self) -> pl.Series:
        """Boolean Series: True where the molecule or query is present and has atoms.

        :raises TypeError: If the Series is not MoleculeType or QueryType.
        """
        self._require("is_valid", MoleculeType, QueryType)
        return pl.Series(self._series.name, [_is_valid_mol(v) for v in self._series.to_list()], dtype=pl.Boolean)

    def to_smiles(self, flavor: None = None, *, smiles_options: Mapping[str, Any] | None = None) -> pl.Series:
        """SMILES strings; canonical isomeric by default, null for missing molecules.

        :param flavor: Must be ``None``; use *smiles_options* (keyword arguments of ``Chem.MolToSmiles``).
        :raises UnsupportedOptionError: If *flavor* is not ``None``.
        :raises TypeError: If the Series is not MoleculeType.
        """
        require_none("flavor", flavor, instead="smiles_options")
        self._require("to_smiles", MoleculeType)
        options = dict(smiles_options or {})
        values = [None if m is None else Chem.MolToSmiles(m, **options) for m in self._series.to_list()]
        return pl.Series(self._series.name, values, dtype=pl.String)

    # ------------------------------------------------------------------ search

    def substructure_search(self, pattern: str | Chem.Mol, *, adjustH: bool = False) -> pl.Series:
        """Boolean Series: True where the molecule matches *pattern*; missing or empty rows are False.

        :param pattern: SMARTS string or RDKit molecule.
        :param adjustH: Must be ``False``.
        :raises InvalidSMARTS: If the SMARTS does not parse.
        :raises UnsupportedOptionError: If *adjustH* is ``True``.
        :raises TypeError: If the Series is not MoleculeType, or *pattern* is an OpenEye object.
        """
        require_false("adjustH", adjustH)
        self._require("substructure_search", MoleculeType)
        query = _prepare_pattern(pattern)

        def match(mol: Chem.Mol | None) -> bool:
            if not _is_valid_mol(mol):
                return False
            try:
                return bool(mol.HasSubstructMatch(query))
            except (RuntimeError, ValueError):
                return False

        return pl.Series(self._series.name, [match(m) for m in self._series.to_list()], dtype=pl.Boolean)

    def substructure_filter(self, pattern: str | Chem.Mol, *, adjustH: bool = False) -> pl.Series:
        """Inverse of :meth:`substructure_search`, so missing or empty rows are True (spec section 14, Task 38)."""
        return ~self.substructure_search(pattern, adjustH=adjustH)

    # ------------------------------------------------------------------ fingerprints

    def create_fingerprints(
        self,
        fptype: str | None,
        num_bits: int,
        min_distance: int,
        max_distance: int,
        atom_type: str | int | None = None,
        bond_type: str | int | None = None,
        *,
        desalt: bool = True,
        quiet: bool = True,
        fingerprint_options: Mapping[str, Any] | None = None,
    ) -> pl.Series:
        """FingerprintType Series; parameters as :func:`rdpolars.fingerprint.fingerprint_maker`.

        The parameters are stored in the new Series' metadata.

        :raises TypeError: If the Series is not MoleculeType.
        """
        self._require("create_fingerprints", MoleculeType)
        fps = list(
            make_fingerprints(
                self._series.to_list(), fptype, num_bits, min_distance, max_distance, atom_type, bond_type,
                desalt=desalt, quiet=quiet, fingerprint_options=fingerprint_options,
            )
        )
        new_series = pl.Series(self._series.name, fps, dtype=FingerprintType())
        _series_metadata.set(new_series, {
            "fptype": fptype,
            "num_bits": num_bits,
            "min_distance": min_distance,
            "max_distance": max_distance,
            "atom_type": atom_type,
            "bond_type": bond_type,
            "desalt": desalt,
            "fingerprint_options": dict(fingerprint_options or {}),
        })
        return new_series

    def create_numpy_fingerprints(
        self,
        fptype: str | None,
        num_bits: int,
        min_distance: int,
        max_distance: int,
        atom_type: str | int | None = None,
        bond_type: str | int | None = None,
        *,
        desalt: bool = True,
        quiet: bool = True,
        fingerprint_options: Mapping[str, Any] | None = None,
    ) -> pl.Series:
        """Object Series of boolean numpy arrays, one per molecule."""
        self._require("create_numpy_fingerprints", MoleculeType)
        fps = make_numpy_fingerprints(
            self._series.to_list(), fptype, num_bits, min_distance, max_distance, atom_type, bond_type,
            desalt=desalt, quiet=quiet, fingerprint_options=fingerprint_options,
        )
        return pl.Series(self._series.name, fps, dtype=pl.Object)

    def copy_fingerprints(self) -> pl.Series:
        """Copy every fingerprint and the metadata, keeping the token."""
        self._require("copy_fingerprints", FingerprintType)
        copied = [None if fp is None else _copy_fingerprint(fp) for fp in self._series.to_list()]
        return self._with_metadata_of(pl.Series(self._series.name, copied, dtype=FingerprintType(self.token)))

    def fp_num_bits(self) -> int | None:
        """Size of the first present fingerprint, or ``None``."""
        self._require("fp_num_bits", FingerprintType)
        for fp in self._series.to_list():
            if fp is not None:
                return int(fp.GetNumBits())
        return None

    def to_hex_strings(self) -> pl.Series:
        """RDKit FPS hex strings; missing fingerprints give ``""`` (as oepolars).

        The strings are not interchangeable with OpenEye fingerprint hex from oepolars.
        """
        self._require("to_hex_strings", FingerprintType)
        values = ["" if fp is None else to_hex_string(fp) for fp in self._series.to_list()]
        return pl.Series(self._series.name, values, dtype=pl.String)

    def fp_to_numpy(self, quiet: bool = True) -> np.ndarray:
        """2D boolean array, one row per fingerprint; missing fingerprints are rows of False."""
        self._require("fp_to_numpy", FingerprintType)
        n_bits = self.fp_num_bits()
        if n_bits is None:
            return np.array([], dtype=bool).reshape(0, 0)
        rows = [np.zeros(n_bits, dtype=bool) if fp is None else to_numpy_fp(fp) for fp in self._series.to_list()]
        return np.vstack(rows) if rows else np.array([], dtype=bool).reshape(0, n_bits)

    def _compare(self, other: "pl.Series | ExplicitBitVect", func: Any, method: str) -> pl.Series:
        self._require(method, FingerprintType)
        fps = self._series.to_list()
        if isinstance(other, ExplicitBitVect):
            values = [math.nan if fp is None else float(func(fp, other)) for fp in fps]
        elif isinstance(other, pl.Series):
            if not isinstance(other.dtype, FingerprintType):
                raise TypeError(f"other must be FingerprintType Series, got {other.dtype}")
            if len(other) != len(self._series):
                raise ValueError(
                    f"Cannot compare Series of different lengths: {len(self._series)} vs {len(other)}"
                )
            values = [
                math.nan if a is None or b is None else float(func(a, b))
                for a, b in zip(fps, other.to_list(), strict=True)
            ]
        else:
            raise TypeError(f"Cannot compare FingerprintType with {type(other).__name__}")
        return pl.Series(self._series.name, values, dtype=pl.Float64)

    def tanimoto(self, other: "pl.Series | ExplicitBitVect") -> pl.Series:
        """Tanimoto similarity against one fingerprint or element-wise against a Series (NaN for missing).

        :raises ValueError: For Series of different lengths, or fingerprints of different sizes.
        """
        # The size-checked metric, because RDKit's own TanimotoSimilarity folds the longer fingerprint.
        return self._compare(other, tanimoto_similarity, "tanimoto")

    def jaccard(self, other: "pl.Series | ExplicitBitVect") -> pl.Series:
        """Jaccard distance (``1 - tanimoto``) against one fingerprint or a Series (NaN for missing).

        :raises ValueError: For Series of different lengths, or fingerprints of different sizes.
        """
        return self._compare(other, jaccard_distance, "jaccard")

    def pdist(self, metric: str = "tanimoto") -> np.ndarray:
        """Compressed pairwise matrix over the present fingerprints."""
        self._require("pdist", FingerprintType)
        return fpdist([fp for fp in self._series.to_list() if fp is not None], metric)
