import gzip

import polars as pl
import pytest
from rdkit import Chem

import rdpolars as rdpl
from rdpolars.exceptions import UnsupportedOptionError
from rdpolars.util import bytes_to_mol
from tests._util import make_mol


def _read_sdf(path):
    """Read an SD file back with RDKit (Task 44's reader may not exist yet)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        return [m for m in Chem.ForwardSDMolSupplier(handle) if m is not None]


def _frame():
    return pl.DataFrame([
        pl.Series("Molecule", [make_mol("CCO", "ethanol"), make_mol("c1ccccc1", "benzene"), None],
                  dtype=rdpl.MoleculeType()),
        pl.Series("MW", [46.07, 78.11, None]),
    ])


def _null_frame():
    return pl.DataFrame([pl.Series("Molecule", [None, None], dtype=rdpl.MoleculeType())])


class TestWithToken:
    def test_sets_and_clears_token(self):
        df = _frame().chem.with_token("Molecule", "tok")
        assert df.schema["Molecule"].token == "tok"
        assert df.chem.with_token("Molecule", None).schema["Molecule"].token is None

    def test_rejects_plain_columns(self):
        with pytest.raises(TypeError, match="with_token"):
            _frame().chem.with_token("MW", "tok")


class TestAsMolecule:
    def test_converts_named_columns(self):
        df = pl.DataFrame({"smi": ["CCO", "c1ccccc1"], "n": [1, 2]}).chem.as_molecule("smi")
        assert df.schema["smi"].ext_name() == "rdmolecule"
        assert df.schema["n"] == pl.Int64

    def test_missing_column(self):
        with pytest.raises(KeyError):
            pl.DataFrame({"smi": ["CCO"]}).chem.as_molecule("nope")

    def test_options_validated_without_columns(self):
        """Options are checked at entry, so an empty column list still rejects them (as in Task 45)."""
        df = pl.DataFrame({"smi": ["CCO"]})
        with pytest.raises(UnsupportedOptionError):
            df.chem.as_molecule([], molecule_format="oeb")
        with pytest.raises(ValueError):
            df.chem.as_molecule([], molecule_type="no-such-type")


class TestAsQuery:
    def test_converts(self):
        df = pl.DataFrame({"q": ["[#6]", "[#8]"]}).chem.as_query("q")
        assert df.schema["q"].ext_name() == "rdquery"

    def test_query_format_validated_without_columns(self):
        with pytest.raises(UnsupportedOptionError):
            pl.DataFrame({"q": ["[#6]"]}).chem.as_query([], query_format="smirks")


class TestFilterValid:
    def test_drops_null_and_invalid_rows(self):
        assert _frame().chem.filter_valid("Molecule").height == 2

    def test_plain_columns_use_null_check(self):
        assert _frame().chem.filter_valid(["Molecule", "MW"]).height == 2

    def test_no_columns_means_every_molecule_column(self):
        """filter_valid() checks every MoleculeType column, ignoring plain columns (rdpandas Task 39)."""
        df = pl.DataFrame([
            pl.Series("a", [make_mol("CCO"), None, Chem.Mol(), make_mol("C")], dtype=rdpl.MoleculeType()),
            pl.Series("b", [make_mol("CC"), make_mol("O"), make_mol("N"), None], dtype=rdpl.MoleculeType()),
            pl.Series("n", [None, 2, 3, 4]),
        ])
        assert df.chem.filter_valid().height == 1
        assert df.chem.filter_valid()["n"].to_list() == [None]

    def test_no_columns_without_molecule_columns_keeps_every_row(self):
        df = pl.DataFrame({"n": [1, None]})
        assert df.chem.filter_valid().height == 2


class TestSubstructure:
    def test_search_and_filter(self):
        df = _frame()
        assert df.chem.substructure_search("Molecule", "c1ccccc1")["MW"].to_list() == [78.11]
        assert df.chem.substructure_filter("Molecule", "c1ccccc1")["MW"].to_list() == [46.07, None]

    def test_filter_keeps_empty_molecules(self):
        """substructure_filter is the inverse of search, so empty molecules stay (spec section 14, Task 38)."""
        df = pl.DataFrame([
            pl.Series("Molecule", [make_mol("c1ccccc1"), Chem.Mol(), None], dtype=rdpl.MoleculeType()),
            pl.Series("n", [1, 2, 3]),
        ])
        assert df.chem.substructure_filter("Molecule", "c1ccccc1")["n"].to_list() == [2, 3]

    def test_adjust_h_rejected_on_empty_frame(self):
        with pytest.raises(UnsupportedOptionError):
            _null_frame().chem.substructure_filter("Molecule", "C", adjustH=True)


class TestDetectMoleculeColumns:
    def test_detects_smiles_strings_and_mol_objects(self):
        df = pl.DataFrame({
            "smi": ["CCO", "c1ccccc1", "CC(=O)O"],
            "names": ["a", "b", "c"],
            "objs": pl.Series([make_mol("CCO"), make_mol("CC"), None], dtype=pl.Object),
        })
        out = df.chem.detect_molecule_columns()
        assert out.schema["smi"].ext_name() == "rdmolecule"
        assert out.schema["objs"].ext_name() == "rdmolecule"
        assert out.schema["names"] == pl.String


class TestWriteSDF:
    def test_round_trip_with_titles_and_sd_columns(self, tmp_path):
        path = tmp_path / "out.sdf"
        _frame().chem.write_sdf(path, molecule_column="Molecule", sd_columns=["MW"])
        back = _read_sdf(path)
        assert [m.GetProp("_Name") for m in back] == ["ethanol", "benzene"]
        assert [m.GetProp("MW") for m in back] == ["46.07", "78.11"]

    def test_title_column_overrides_and_stored_molecules_unchanged(self, tmp_path):
        df = _frame().with_columns(pl.Series("name", ["x", "y", "z"]))
        df.chem.write_sdf(tmp_path / "out.sdf", molecule_column="Molecule", title_column="name", sd_columns=["MW"])
        assert [m.GetProp("_Name") for m in _read_sdf(tmp_path / "out.sdf")] == ["x", "y"]
        assert df["Molecule"][0].GetProp("_Name") == "ethanol"
        assert not df["Molecule"][0].HasProp("MW")

    def test_one_record_per_conformer(self, tmp_path):
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(make_mol("CCO", "conf"))
        AllChem.EmbedMultipleConfs(mol, 3, randomSeed=11)
        df = pl.DataFrame([pl.Series("Molecule", [mol], dtype=rdpl.MoleculeType())])
        df.chem.write_sdf(tmp_path / "c.sdf", molecule_column="Molecule")
        assert len(_read_sdf(tmp_path / "c.sdf")) == 3

    def test_gzip_output(self, tmp_path):
        _frame().chem.write_sdf(tmp_path / "out.sdf.gz", molecule_column="Molecule")
        assert len(_read_sdf(tmp_path / "out.sdf.gz")) == 2

    def test_requires_molecule_column(self, tmp_path):
        with pytest.raises(TypeError):
            _frame().chem.write_sdf(tmp_path / "x.sdf", molecule_column="MW")
        with pytest.raises(KeyError):
            _frame().chem.write_sdf(tmp_path / "x.sdf", molecule_column="nope")

    def test_keeps_molecule_properties(self, tmp_path):
        """The molecule's own SD properties are written along with sd_columns."""
        df = pl.DataFrame([
            pl.Series("Molecule", [make_mol("CCO", "ethanol", source="vendor")], dtype=rdpl.MoleculeType()),
            pl.Series("MW", [46.07]),
        ])
        df.chem.write_sdf(tmp_path / "p.sdf", molecule_column="Molecule", sd_columns=["MW"])
        (back,) = _read_sdf(tmp_path / "p.sdf")
        assert back.GetProp("source") == "vendor" and back.GetProp("MW") == "46.07"

    def test_extension_chooses_format(self, tmp_path):
        """As oemolostream does for oepolars, a .smi path written by write_sdf holds SMILES."""
        _frame().chem.write_sdf(tmp_path / "out.smi", molecule_column="Molecule")
        assert (tmp_path / "out.smi").read_text().splitlines() == ["CCO ethanol", "c1ccccc1 benzene"]

    def test_bad_writer_option_on_empty_frame_creates_no_file(self, tmp_path):
        path = tmp_path / "x.sdf"
        with pytest.raises(TypeError, match="writer_options"):
            _null_frame().chem.write_sdf(path, molecule_column="Molecule", writer_options={"bogus": True})
        assert not path.exists()

    def test_line_breaks_in_titles(self, tmp_path, caplog):
        df = _frame().with_columns(pl.Series("name", ["a\r\nb", "c\nd", None]))
        df.chem.write_sdf(tmp_path / "t.sdf", molecule_column="Molecule", title_column="name")
        assert [m.GetProp("_Name") for m in _read_sdf(tmp_path / "t.sdf")] == ["a b", "c d"]
        assert caplog.text.count("Replaced line separators") == 1


class TestWriteSMI:
    def test_writes_smiles_and_titles(self, tmp_path):
        path = tmp_path / "out.smi"
        _frame().chem.write_smi(path, molecule_column="Molecule")
        assert path.read_text().splitlines() == ["CCO ethanol", "c1ccccc1 benzene"]

    def test_line_breaks_in_titles_become_spaces(self, tmp_path, caplog):
        df = pl.DataFrame([
            pl.Series("Molecule", [make_mol("CCO", "a\r\n\nb"), make_mol("C", "c\rd")], dtype=rdpl.MoleculeType()),
        ])
        df.chem.write_smi(tmp_path / "t.smi", molecule_column="Molecule")
        assert (tmp_path / "t.smi").read_text().splitlines() == ["CCO a b", "C c d"]
        assert caplog.text.count("Replaced line separators") == 1
        assert df["Molecule"][0].GetProp("_Name") == "a\r\n\nb"

    def test_empty_molecules_are_skipped(self, tmp_path, caplog):
        df = pl.DataFrame([pl.Series("Molecule", [Chem.Mol(), make_mol("CCO")], dtype=rdpl.MoleculeType())])
        df.chem.write_smi(tmp_path / "e.smi", molecule_column="Molecule")
        assert (tmp_path / "e.smi").read_text().splitlines() == ["CCO"]
        assert "Skipped 1 empty molecule" in caplog.text


class TestWriteMoleculeCSV:
    def test_writes_smiles_column(self, tmp_path):
        path = tmp_path / "out.csv"
        _frame().chem.write_molecule_csv(path, molecule_column="Molecule")
        back = pl.read_csv(path)
        assert back.columns == ["MW", "smiles"]
        assert back["smiles"].to_list() == ["CCO", "c1ccccc1", None]

    def test_smiles_column_named_like_molecule_column(self, tmp_path):
        """The SMILES replace the molecules in place instead of being dropped with them."""
        path = tmp_path / "same.csv"
        _frame().chem.write_molecule_csv(path, molecule_column="Molecule", smiles_column="Molecule")
        assert pl.read_csv(path)["Molecule"].to_list() == ["CCO", "c1ccccc1", None]

    def test_retained_molecule_column_is_written_as_smiles(self, tmp_path):
        path = tmp_path / "keep.csv"
        _frame().chem.write_molecule_csv(path, molecule_column="Molecule", drop_molecule=False)
        back = pl.read_csv(path)
        assert back.columns == ["Molecule", "MW", "smiles"]
        assert back["Molecule"].to_list() == ["CCO", "c1ccccc1", None]
        assert back["smiles"].to_list() == ["CCO", "c1ccccc1", None]

    def test_other_molecule_columns_are_written_as_smiles(self, tmp_path):
        path = tmp_path / "two.csv"
        df = _frame().with_columns(pl.col("Molecule").alias("Other"))
        df.chem.write_molecule_csv(path, molecule_column="Molecule")
        back = pl.read_csv(path)
        assert back.columns == ["MW", "Other", "smiles"]
        assert back["Other"].to_list() == ["CCO", "c1ccccc1", None]

    def test_other_object_column_raises_before_creating_anything(self, tmp_path):
        path = tmp_path / "keep.csv"
        path.write_text("old\n")
        df = _frame().with_columns(pl.Series("Blob", [object(), object(), object()], dtype=pl.Object))
        with pytest.raises(TypeError, match="Blob"):
            df.chem.write_molecule_csv(path, molecule_column="Molecule")
        assert path.read_text() == "old\n"
        assert [p.name for p in tmp_path.iterdir()] == ["keep.csv"]

    def test_bad_smiles_option_on_empty_frame_creates_no_file(self, tmp_path):
        path = tmp_path / "x.csv"
        with pytest.raises(TypeError, match="smiles_options"):
            _null_frame().chem.write_molecule_csv(path, molecule_column="Molecule", smiles_options={"bogus": 1})
        assert not path.exists()

    def test_failed_write_keeps_existing_file(self, tmp_path):
        path = tmp_path / "keep.csv"
        path.write_text("old\n")
        with pytest.raises(TypeError):
            _frame().chem.write_molecule_csv(path, molecule_column="Molecule", no_such_csv_option=1)
        assert path.read_text() == "old\n"
        assert [p.name for p in tmp_path.iterdir()] == ["keep.csv"]


class TestWriteParquet:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "out.parquet"
        _frame().chem.write_parquet(path)
        stored = pl.read_parquet(path)
        assert stored.schema["Molecule"] == pl.Binary
        assert bytes_to_mol(stored["Molecule"][0]).GetProp("_Name") == "ethanol"
        assert stored["Molecule"].to_list()[2] is None

    def test_explicit_non_molecule_column(self, tmp_path):
        with pytest.raises(TypeError):
            _frame().chem.write_parquet(tmp_path / "x.parquet", molecule_columns=["MW"])

    def test_failed_write_keeps_existing_file(self, tmp_path):
        path = tmp_path / "keep.parquet"
        path.write_bytes(b"old")
        with pytest.raises(TypeError):
            _frame().chem.write_parquet(path, no_such_parquet_option=1)
        assert path.read_bytes() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["keep.parquet"]
