import polars as pl
import pytest
from rdkit import Chem

import rdpolars as rdpl
from rdpolars.types.molecule import _coerce_molecule, _copy_molecule, _normalize_molecule_type
from tests._util import make_mol


class TestMoleculeTypeCreation:
    def test_registered_name_is_prefixed(self):
        """Decision record: RDKit dtypes register as rdmolecule so they never collide with oepolars."""
        assert rdpl.MoleculeType().ext_name() == "rdmolecule"

    def test_series_holds_mols_and_nulls(self):
        s = pl.Series("mol", [make_mol("CCO"), None], dtype=rdpl.MoleculeType())
        assert s.dtype.ext_name() == "rdmolecule"
        assert isinstance(s.to_list()[0], Chem.Mol)
        assert s.to_list()[1] is None


class TestMoleculeTypeKind:
    def test_values(self):
        assert [k.value for k in rdpl.MoleculeTypeKind] == ["default", "mol", "rwmol"]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, rdpl.MoleculeTypeKind.DEFAULT),
            ("mol", rdpl.MoleculeTypeKind.MOL),
            ("RW-Mol", rdpl.MoleculeTypeKind.RWMOL),
            (Chem.Mol, rdpl.MoleculeTypeKind.MOL),
            (Chem.RWMol, rdpl.MoleculeTypeKind.RWMOL),
        ],
    )
    def test_normalize(self, value, expected):
        assert _normalize_molecule_type(value) == expected


class TestMoleculeCopy:
    def test_copy_keeps_properties_and_conformers(self):
        mol = make_mol("CCO", "ethanol", MW="46.07")
        mol = Chem.AddHs(mol)
        from rdkit.Chem import AllChem

        AllChem.EmbedMultipleConfs(mol, 2, randomSeed=7)
        copied = _copy_molecule(mol)
        assert copied is not mol
        assert copied.GetProp("_Name") == "ethanol"
        assert copied.GetProp("MW") == "46.07"
        assert copied.GetNumConformers() == 2

    def test_copy_no_title_clears_name_on_copy_only(self):
        mol = make_mol("CCO", "ethanol")
        copied = _copy_molecule(mol, no_title=True)
        assert not copied.HasProp("_Name")
        assert mol.GetProp("_Name") == "ethanol"

    def test_coerce_to_rwmol(self):
        assert type(_coerce_molecule(make_mol("CCO"), "rwmol")) is Chem.RWMol

    def test_coerce_default_returns_same_object(self):
        mol = make_mol("CCO")
        assert _coerce_molecule(mol, None) is mol
