"""F4 parameter-compatibility rows for the DataFrame namespace and writers (spec F4, G4)."""

import polars as pl
import pytest
from rdkit import Chem

import rdpolars as rdpl
from rdpolars.exceptions import UnsupportedOptionError
from rdpolars.util import bytes_to_mol


def _mol_frame():
    return pl.DataFrame([pl.Series("Molecule", [Chem.MolFromSmiles("CCO")], dtype=rdpl.MoleculeType())])


class TestF4ReaderWriterFlavorWriters:
    """flavor on write_sdf and write_smi accepts only None; use writer_options."""

    @pytest.mark.parametrize("method", ["write_sdf", "write_smi"])
    def test_flavor_raises(self, method, tmp_path):
        with pytest.raises(UnsupportedOptionError, match="writer_options"):
            getattr(_mol_frame().chem, method)(tmp_path / "x.out", molecule_column="Molecule", flavor=1)

    def test_writer_options_reach_the_writer(self, tmp_path):
        path = tmp_path / "x.sdf"
        _mol_frame().chem.write_sdf(path, molecule_column="Molecule", writer_options={"forceV3000": True})
        assert "V3000" in path.read_text()


class TestF4SmilesFlavorCsv:
    """write_molecule_csv smiles_flavor defaults to None; use smiles_options."""

    def test_smiles_flavor_raises(self, tmp_path):
        with pytest.raises(UnsupportedOptionError, match="smiles_options"):
            _mol_frame().chem.write_molecule_csv(tmp_path / "x.csv", molecule_column="Molecule", smiles_flavor=1)

    def test_smiles_options(self, tmp_path):
        df = pl.DataFrame([pl.Series("Molecule", [Chem.MolFromSmiles("C[C@H](N)O")], dtype=rdpl.MoleculeType())])
        df.chem.write_molecule_csv(tmp_path / "x.csv", molecule_column="Molecule",
                                   smiles_options={"isomericSmiles": False})
        assert pl.read_csv(tmp_path / "x.csv")["smiles"].to_list() == ["CC(N)O"]


class TestF4ParquetRoundTrip:
    """write_parquet stores Mol.ToBinary() with all properties; titles and SD properties survive."""

    def test_round_trip_keeps_title_and_properties(self, tmp_path):
        mol = Chem.MolFromSmiles("CCO")
        mol.SetProp("_Name", "ethanol")
        mol.SetProp("MW", "46.07")
        df = pl.DataFrame([pl.Series("Molecule", [mol], dtype=rdpl.MoleculeType())])
        df.chem.write_parquet(tmp_path / "x.parquet")
        stored = pl.read_parquet(tmp_path / "x.parquet")
        assert stored.schema["Molecule"] == pl.Binary
        back = bytes_to_mol(stored["Molecule"][0])
        assert back.GetProp("_Name") == "ethanol" and back.GetProp("MW") == "46.07"


class TestF4DetectMoleculeColumns:
    """Object columns of mostly Chem.Mol and SMILES string columns are detected."""

    def test_short_words_are_not_smiles(self):
        out = pl.DataFrame({"w": ["a", "b", "c"]}).chem.detect_molecule_columns()
        assert out.schema["w"] == pl.String

    def test_mostly_mol_objects_with_a_stray_value_raises(self):
        """As in oepolars, a detected Object column is converted whole; a stray int raises TypeError."""
        objs = pl.Series("o", [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CC"), 3], dtype=pl.Object)
        with pytest.raises(TypeError, match="int"):
            pl.DataFrame([objs]).chem.detect_molecule_columns()
