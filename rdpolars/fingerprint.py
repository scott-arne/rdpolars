"""Fingerprint generation, conversion and comparison for RDKit bit vectors."""

import itertools
import math
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Literal

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.DataStructs import ExplicitBitVect
from tqdm.auto import tqdm

from rdpolars._options import require_none
from rdpolars.exceptions import UnsupportedOptionError

FingerprintTypeName = Literal["path", "circular", "maccs"]
FINGERPRINT_TYPES: tuple[str, ...] = ("path", "circular", "maccs")
_OPENEYE_ONLY_TYPES = frozenset({"tree", "lingo"})


# =============================================================================
# Fingerprint generation
# =============================================================================


def fingerprint_maker(
    fptype: str | None,
    num_bits: int,
    min_distance: int,
    max_distance: int,
    atom_type: str | int | None = None,
    bond_type: str | int | None = None,
    *,
    fingerprint_options: Mapping[str, Any] | None = None,
) -> Callable[[Chem.Mol], ExplicitBitVect]:
    """Create a function that makes one fingerprint from a molecule.

    :param fptype: ``path``, ``circular`` or ``maccs`` (case-insensitive); ``None`` means ``path``.
    :param num_bits: Fingerprint size (``fpSize``); ignored by ``maccs``.
    :param min_distance: Minimum path length; ``0`` maps to RDKit's minimum of one bond. Must be
        ``0`` for ``circular``. Ignored by ``maccs``.
    :param max_distance: Maximum path length, or the Morgan radius for ``circular``.
    :param atom_type: Must be ``None``; RDKit atom invariants go in *fingerprint_options*.
    :param bond_type: Must be ``None``; RDKit bond invariants go in *fingerprint_options*.
    :param fingerprint_options: Extra keyword arguments for the RDKit fingerprint generator.
    :returns: Function from molecule to ``ExplicitBitVect``.
    :raises UnsupportedOptionError: For ``tree``/``lingo``, OpenEye atom or bond types, or a
        non-zero circular minimum radius.
    :raises TypeError: For *fingerprint_options* with ``maccs``, or options the generator rejects.
    :raises KeyError: For an unknown fingerprint type.
    """
    name = "path" if fptype is None else fptype.lower()
    if name in _OPENEYE_ONLY_TYPES:
        raise UnsupportedOptionError("fptype", fptype, instead="'path', 'circular' or 'maccs'")
    require_none("atom_type", atom_type, instead="fingerprint_options (for example atomInvariantsGenerator)")
    require_none("bond_type", bond_type, instead="fingerprint_options (for example bondInvariantsGenerator)")
    options = dict(fingerprint_options or {})

    if name == "path":
        # RDKit paths start at one bond; OpenEye's length-0 paths are single atoms, which RDKit does not hash.
        path_generator = rdFingerprintGenerator.GetRDKitFPGenerator(
            minPath=max(min_distance, 1), maxPath=max_distance, fpSize=num_bits, **options
        )
        return path_generator.GetFingerprint
    if name == "circular":
        if min_distance != 0:
            # Morgan fingerprints always include radius 0; accepting the value and ignoring it would repeat an
            # oepolars defect.
            raise UnsupportedOptionError(
                "min_distance", min_distance, reason="Morgan fingerprints have no minimum radius"
            )
        morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=max_distance, fpSize=num_bits, **options)
        return morgan_generator.GetFingerprint
    if name == "maccs":
        if options:
            raise TypeError("maccs fingerprints take no fingerprint_options")
        return typing.cast(Callable[[Chem.Mol], ExplicitBitVect], MACCSkeys.GenMACCSKeys)
    raise KeyError(f"Unknown fingerprint type {fptype} (valid: path / circular / maccs)")


def make_fingerprints(
    data: Iterable[Chem.Mol | None],
    fptype: str | None,
    num_bits: int,
    min_distance: int,
    max_distance: int,
    atom_type: str | int | None = None,
    bond_type: str | int | None = None,
    desalt: bool = True,
    quiet: bool = True,
    *,
    fingerprint_options: Mapping[str, Any] | None = None,
) -> Iterator[ExplicitBitVect | None]:
    """Generate fingerprints from molecules without modifying them.

    Each molecule is sanitized as a copy before *desalt* keeps its largest fragment, as in rdpandas, so both
    packages give the same fingerprint for the same molecule.

    :param data: Molecules; ``None`` entries give ``None``.
    :param desalt: Fingerprint the largest fragment (computed on a copy).
    :param quiet: Silence the progress bar.
    :returns: Iterator of fingerprints; ``None`` for missing or empty molecules and for molecules that fail
        sanitization.
    :raises TypeError: If an entry is not an RDKit molecule.

    The other parameters are those of :func:`fingerprint_maker`.
    """
    make_fp = fingerprint_maker(
        fptype, num_bits, min_distance, max_distance, atom_type, bond_type, fingerprint_options=fingerprint_options
    )
    chooser = rdMolStandardize.LargestFragmentChooser() if desalt else None

    for mol in tqdm(data, desc="Generate Fingerprints", unit="mol", disable=quiet):
        if mol is None:
            yield None
            continue
        if not isinstance(mol, Chem.Mol):
            raise TypeError(f"Expected list of molecule objects but encountered a {type(mol).__name__}")
        if mol.GetNumAtoms() == 0:
            yield None
            continue
        # A molecule read with sanitize=False can hold atoms RDKit's generators reject (a pentavalent carbon raises
        # AtomValenceException); such a row gets no fingerprint rather than aborting the whole column.
        work = Chem.Mol(mol)
        try:
            Chem.SanitizeMol(work)
        except Chem.rdchem.MolSanitizeException:
            yield None
            continue
        yield make_fp(chooser.choose(work) if chooser is not None else work)


def make_numpy_fingerprints(
    data: Iterable[Chem.Mol | None],
    fptype: str | None,
    num_bits: int,
    min_distance: int,
    max_distance: int,
    atom_type: str | int | None = None,
    bond_type: str | int | None = None,
    desalt: bool = True,
    quiet: bool = True,
    *,
    fingerprint_options: Mapping[str, Any] | None = None,
) -> list[np.ndarray | None]:
    """Generate fingerprints and convert them to boolean numpy arrays (see :func:`make_fingerprints`)."""
    return iterable_to_numpy_fps(
        list(
            make_fingerprints(
                data, fptype, num_bits, min_distance, max_distance, atom_type, bond_type,
                desalt=desalt, quiet=quiet, fingerprint_options=fingerprint_options,
            )
        ),
        quiet=quiet,
    )


# =============================================================================
# Conversion
# =============================================================================


def to_hex_string(fp: ExplicitBitVect) -> str:
    """Return the RDKit FPS hex text of *fp* (not interchangeable with OpenEye hex strings)."""
    return str(DataStructs.BitVectToFPSText(fp))


def from_hex_string(text: str) -> ExplicitBitVect:
    """Parse RDKit FPS hex text.

    :raises ValueError: For text RDKit cannot parse, such as OpenEye hex strings (odd length).
    """
    return DataStructs.CreateFromFPSText(text)


def to_numpy_fp(fp: ExplicitBitVect | str | None, fp_info: None = None) -> np.ndarray | None:
    """Convert a fingerprint (or its FPS hex text) to a boolean array; bit *i* is element *i*.

    :param fp: Fingerprint, FPS hex text, or None.
    :param fp_info: OpenEye fingerprint information in oepolars; only None.
    :raises TypeError: For any other input type.
    :raises UnsupportedOptionError: If *fp_info* is not None.
    """
    require_none("fp_info", fp_info)
    if fp is None:
        return None
    if isinstance(fp, str):
        fp = from_hex_string(fp)
    if not isinstance(fp, ExplicitBitVect):
        raise TypeError(f"Fingerprint must be either hex string or ExplicitBitVect not {type(fp).__name__}")
    arr = np.zeros((fp.GetNumBits(),), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.astype(bool)


def iterable_to_numpy_fps(
    fps: Iterable[ExplicitBitVect | str | None],
    quiet: bool = True,
) -> list[np.ndarray | None]:
    """Convert fingerprints to boolean arrays, keeping ``None`` entries."""
    return [to_numpy_fp(fp) for fp in tqdm(fps, desc="Converting Fingerprints", unit="fp", disable=quiet)]


# =============================================================================
# Similarity calculations
# =============================================================================


def _check_sizes(sizes: Iterable[int]) -> int | None:
    """Return the one size shared by all fingerprints, or ``None`` when there are none.

    RDKit's similarity functions fold the longer of two fingerprints and return a number, which is meaningless
    across fingerprint types, so every metric goes through this check.

    :raises ValueError: When two sizes differ, naming the first two different ones.
    """
    first: int | None = None
    for size in sizes:
        if first is None:
            first = size
        elif size != first:
            raise ValueError(f"Fingerprint sizes differ: {first} vs {size}")
    return first


def _checked(
    func: Callable[[ExplicitBitVect, ExplicitBitVect], float],
) -> Callable[[ExplicitBitVect, ExplicitBitVect], float]:
    """Wrap an RDKit similarity function so that it raises for fingerprints of different sizes."""

    def metric(a: ExplicitBitVect, b: ExplicitBitVect) -> float:
        _check_sizes((a.GetNumBits(), b.GetNumBits()))
        return func(a, b)

    metric.__name__ = func.__name__
    metric.__doc__ = f"RDKit {func.__name__}; raises ValueError for fingerprints of different sizes."
    return metric


tanimoto_similarity = _checked(DataStructs.TanimotoSimilarity)
dice_similarity = _checked(DataStructs.DiceSimilarity)
cosine_similarity = _checked(DataStructs.CosineSimilarity)


def _bit_counts(a: ExplicitBitVect, b: ExplicitBitVect) -> tuple[int, int, int, int, int]:
    """Return ``(only_a, only_b, both, neither, n)`` for two fingerprints of equal size."""
    n = a.GetNumBits()
    _check_sizes((n, b.GetNumBits()))
    both = (a & b).GetNumOnBits()
    only_a = a.GetNumOnBits() - both
    only_b = b.GetNumOnBits() - both
    return only_a, only_b, both, n - only_a - only_b - both, n


def euclidean_similarity(a: ExplicitBitVect, b: ExplicitBitVect) -> float:
    """``sqrt((both + neither) / n)``, the value ``OEEuclid`` returns.

    :raises ValueError: For fingerprints of different sizes.
    """
    _, _, both, neither, n = _bit_counts(a, b)
    return math.sqrt((both + neither) / n)


def manhattan_distance(a: ExplicitBitVect, b: ExplicitBitVect) -> float:
    """``(onlyA + onlyB) / n``, the value ``OEManhattan`` returns.

    :raises ValueError: For fingerprints of different sizes.
    """
    only_a, only_b, _, _, n = _bit_counts(a, b)
    return (only_a + only_b) / n


def jaccard_distance(a: ExplicitBitVect, b: ExplicitBitVect) -> float:
    """``1 - tanimoto``.

    :raises ValueError: For fingerprints of different sizes.
    """
    return 1.0 - float(tanimoto_similarity(a, b))


# Fingerprint comparison metric stored as (function, is_similarity_metric), classified as in oepolars.
comparison_metric: dict[str, tuple[Callable[[ExplicitBitVect, ExplicitBitVect], float], bool]] = {
    "tanimoto": (tanimoto_similarity, True),
    "euclidean": (euclidean_similarity, True),
    "dice": (dice_similarity, True),
    "cosine": (cosine_similarity, True),
    "manhattan": (manhattan_distance, False),
    "jaccard": (jaccard_distance, False),
}


def get_comparison_metric(name: str) -> tuple[Callable[[ExplicitBitVect, ExplicitBitVect], float], bool]:
    """Return ``(function, is_similarity_metric)`` for a metric name (case-insensitive).

    :raises KeyError: If the metric is unknown.
    """
    cf = comparison_metric.get(name.lower())
    if cf is None:
        raise KeyError(f"Unknown comparison function: {name}")
    return cf


def fpdist(
    fps: list[ExplicitBitVect],
    metric: str | Callable[[ExplicitBitVect, ExplicitBitVect], float],
) -> np.ndarray:
    """Compressed pairwise matrix (scipy ``pdist`` layout) of *metric* over *fps*.

    :param fps: Fingerprints.
    :param metric: Metric name or a function of two fingerprints.
    :returns: Condensed matrix of length ``n * (n - 1) / 2``.
    :raises ValueError: When the fingerprints differ in size, also for a custom metric.
    """
    cfunc = get_comparison_metric(metric)[0] if isinstance(metric, str) else metric
    _check_sizes(fp.GetNumBits() for fp in fps)
    compressed = np.zeros(shape=math.comb(len(fps), 2))
    for idx, (fp1, fp2) in enumerate(itertools.combinations(fps, 2)):
        compressed[idx] = cfunc(fp1, fp2)
    return compressed
