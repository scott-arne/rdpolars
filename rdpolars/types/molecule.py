"""MoleculeType extension type for RDKit molecules."""

from enum import StrEnum
from typing import TypeAlias

import polars as pl
from rdkit import Chem

from rdpolars._options import is_openeye_object
from rdpolars.exceptions import UnsupportedOptionError


class MoleculeTypeKind(StrEnum):
    """Molecule class to produce when constructing molecule objects."""

    DEFAULT = "default"
    MOL = "mol"
    RWMOL = "rwmol"


MoleculeTypeInput: TypeAlias = MoleculeTypeKind | str | type[Chem.Mol] | None

_MOLECULE_CLASS_BY_TYPE: dict[MoleculeTypeKind, type[Chem.Mol] | None] = {
    MoleculeTypeKind.DEFAULT: None,
    MoleculeTypeKind.MOL: Chem.Mol,
    MoleculeTypeKind.RWMOL: Chem.RWMol,
}
_MOLECULE_TYPE_BY_CLASS: dict[type[Chem.Mol], MoleculeTypeKind] = {
    Chem.Mol: MoleculeTypeKind.MOL,
    Chem.RWMol: MoleculeTypeKind.RWMOL,
}
_MOLECULE_TYPE_BY_STRING: dict[str, MoleculeTypeKind] = {kind.value: kind for kind in MoleculeTypeKind}
_OPENEYE_MOLECULE_TYPES = frozenset({"oemol", "oegraphmol", "oeqmol"})


class MoleculeType(pl.BaseExtension):
    """Polars extension type for RDKit molecules (registered as ``rdmolecule``).

    :param token: Opaque per-column token stored in the dtype metadata; it survives
        polars frame operations and lets clients key column-level settings.
    """

    def __init__(self, token: str | None = None) -> None:
        super().__init__("rdmolecule", pl.Object, token)

    @property
    def token(self) -> str | None:
        """The per-column token, or ``None``."""
        return self.ext_metadata()


def _normalize_molecule_type(molecule_type: MoleculeTypeInput) -> MoleculeTypeKind:
    """Normalize a molecule type selector.

    :param molecule_type: ``None``, a ``MoleculeTypeKind``, its string value, or an RDKit class.
    :returns: Normalized molecule type.
    :raises UnsupportedOptionError: For OpenEye molecule names or classes (F4).
    :raises ValueError: For any other unknown selector.
    """
    if molecule_type is None:
        return MoleculeTypeKind.DEFAULT
    if isinstance(molecule_type, MoleculeTypeKind):
        return molecule_type
    if isinstance(molecule_type, str):
        key = molecule_type.casefold().replace("-", "").replace("_", "").replace(" ", "")
        if key in _OPENEYE_MOLECULE_TYPES:
            raise UnsupportedOptionError("molecule_type", molecule_type, instead="'mol' or 'rwmol'")
        if key in _MOLECULE_TYPE_BY_STRING:
            return _MOLECULE_TYPE_BY_STRING[key]
    if isinstance(molecule_type, type):
        if is_openeye_object(molecule_type):
            raise UnsupportedOptionError("molecule_type", molecule_type, instead="Chem.Mol or Chem.RWMol")
        if molecule_type in _MOLECULE_TYPE_BY_CLASS:
            return _MOLECULE_TYPE_BY_CLASS[molecule_type]
    raise ValueError(f"Unsupported molecule_type: {molecule_type!r}")


def _molecule_class_for_type(molecule_type: MoleculeTypeInput) -> type[Chem.Mol] | None:
    return _MOLECULE_CLASS_BY_TYPE[_normalize_molecule_type(molecule_type)]


def _coerce_molecule(mol: Chem.Mol, molecule_type: MoleculeTypeInput = None) -> Chem.Mol:
    """Return *mol* as the requested class; default mode returns *mol* itself."""
    molecule_cls = _molecule_class_for_type(molecule_type)
    return mol if molecule_cls is None else molecule_cls(mol)


def _clear_mol_title(mol: Chem.Mol) -> None:
    """Clear the ``_Name`` property in place (RDKit conformers carry no titles)."""
    if mol.HasProp("_Name"):
        mol.ClearProp("_Name")


def _copy_molecule(
    mol: Chem.Mol,
    molecule_type: MoleculeTypeInput = None,
    *,
    no_title: bool = False,
) -> Chem.Mol:
    """Copy a molecule with its conformers and properties.

    :param mol: Molecule to copy.
    :param molecule_type: Class of the copy; default keeps the class of *mol*.
    :param no_title: Clear ``_Name`` on the copy.
    :returns: The copy.
    """
    molecule_cls = _molecule_class_for_type(molecule_type)
    copied = (type(mol) if molecule_cls is None else molecule_cls)(mol)
    if no_title:
        _clear_mol_title(copied)
    return copied


pl.register_extension_type("rdmolecule", MoleculeType)
