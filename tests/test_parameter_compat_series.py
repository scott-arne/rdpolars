"""F4 parameter-compatibility rows for the Series namespace (spec F4, G4)."""

import polars as pl
import pytest
from rdkit import Chem

import rdpolars as rdpl
from rdpolars import fingerprint as fpm
from rdpolars import util
from rdpolars.exceptions import UnsupportedOptionError


class TestF4MoleculeFormatSeries:
    """as_molecule format names; OpenEye names and integers raise."""

    def test_rdkit_binary_strings(self):
        text = util.molecule_to_string(Chem.MolFromSmiles("CCO"), "rdkit")
        assert pl.Series("b", [text]).chem.as_molecule("rdkit")[0].GetNumAtoms() == 3

    @pytest.mark.parametrize("fmt", ["oeb", "oez", 2])
    def test_openeye_values_raise(self, fmt):
        with pytest.raises(UnsupportedOptionError, match="molecule_format"):
            pl.Series("s", ["CCO"]).chem.as_molecule(fmt)

    def test_reader_options(self):
        out = pl.Series("s", ["[H]OC"]).chem.as_molecule(reader_options={"removeHs": False})
        assert out[0].GetNumAtoms() == 3


class TestF4SmilesFlavor:
    """to_smiles flavor: default None (canonical isomeric); other values raise; use smiles_options."""

    @pytest.mark.parametrize("flavor", [1, 0x0000FF])
    def test_flavor_raises(self, flavor):
        s = pl.Series("m", [Chem.MolFromSmiles("CCO")], dtype=rdpl.MoleculeType())
        with pytest.raises(UnsupportedOptionError, match="smiles_options"):
            s.chem.to_smiles(flavor)

    def test_smiles_options(self):
        s = pl.Series("m", [Chem.MolFromSmiles("C[C@H](N)O")], dtype=rdpl.MoleculeType())
        assert s.chem.to_smiles(smiles_options={"isomericSmiles": False}).to_list() == ["CC(N)O"]


class TestF4Pattern:
    """pattern is a SMARTS string or Chem.Mol; OpenEye objects raise TypeError; None/invalid rows are False."""

    def test_none_and_empty_rows_are_false(self):
        s = pl.Series("m", [Chem.MolFromSmiles("CCO"), None, Chem.Mol()], dtype=rdpl.MoleculeType())
        assert s.chem.substructure_search("C").to_list() == [True, False, False]

    def test_openeye_pattern_raises(self):
        fake = type("OESubSearch", (), {"__module__": "oechem"})()
        s = pl.Series("m", [Chem.MolFromSmiles("CCO")], dtype=rdpl.MoleculeType())
        with pytest.raises(TypeError, match="OpenEye"):
            s.chem.substructure_search(fake)


class TestF4AdjustH:
    """adjustH accepts only False."""

    def test_true_raises(self):
        s = pl.Series("m", [Chem.MolFromSmiles("CCO")], dtype=rdpl.MoleculeType())
        with pytest.raises(UnsupportedOptionError, match="adjustH"):
            s.chem.substructure_search("C", adjustH=True)
        with pytest.raises(UnsupportedOptionError, match="adjustH"):
            s.chem.substructure_filter("C", adjustH=True)

    def test_false_works(self):
        s = pl.Series("m", [Chem.MolFromSmiles("CCO")], dtype=rdpl.MoleculeType())
        assert s.chem.substructure_search("C", adjustH=False).to_list() == [True]


class TestF4HexStrings:
    """to_hex_strings is RDKit FPS hex; OpenEye hex strings are not accepted."""

    def test_fps_text(self):
        s = pl.Series("m", [Chem.MolFromSmiles("CCO")], dtype=rdpl.MoleculeType())
        fps = s.chem.create_fingerprints("path", 64, 0, 4)
        from rdkit import DataStructs

        assert fps.chem.to_hex_strings()[0] == DataStructs.BitVectToFPSText(fps[0])

    def test_openeye_hex_rejected(self):
        with pytest.raises(ValueError):
            fpm.to_numpy_fp("3A08021000000101J")


class TestF4DesaltSeries:
    """create_fingerprints(desalt=True) leaves the stored molecules unchanged."""

    def test_stored_molecules_unchanged(self):
        s = pl.Series("m", [Chem.MolFromSmiles("CCO.[Na+].[Cl-]"), None], dtype=rdpl.MoleculeType())
        fps = s.chem.create_fingerprints("path", 256, 0, 4, desalt=True)
        assert s[0].GetNumAtoms() == 5
        assert fps.to_list()[1] is None
