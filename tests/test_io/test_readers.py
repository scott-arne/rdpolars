"""Tests for file readers."""

import gzip
import shutil
from pathlib import Path

import polars as pl
import pytest
from rdkit import Chem

import rdpolars as rdpl
from rdpolars.exceptions import FileError
from rdpolars.util import mol_to_bytes
from tests._util import make_mol

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


def _sd_record(smiles: str, title: str, **tags: str) -> str:
    """One SD record for *smiles* titled *title*, with the given SD tags in order."""
    block = Chem.MolToMolBlock(make_mol(smiles, title))
    return block + "".join(f"> <{tag}>\n{value}\n\n" for tag, value in tags.items()) + "$$$$\n"


class TestReadSDF:
    def test_returns_dataframe_with_molecule_column(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf")
        assert isinstance(df, pl.DataFrame)
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
        assert all(isinstance(m, Chem.Mol) for m in df["Molecule"].to_list())

    def test_title_column(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf")
        assert df["Title"].to_list() == ["ethanol", "benzene"]

    def test_sd_data_columns_are_strings(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf")
        assert df["MW"].to_list() == ["46.07", "78.11"]
        assert df.schema["LogP"] == pl.String

    def test_numeric_columns(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", numeric_columns=["MW"])
        assert df["MW"].to_list() == [46.07, 78.11]

    def test_custom_molecule_column(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", molecule_column="Mol")
        assert df.schema["Mol"].ext_name() == "rdmolecule"

    def test_molecule_type_rwmol(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", molecule_type="rwmol")
        assert all(type(m) is Chem.RWMol for m in df["Molecule"].to_list())

    def test_empty_file(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "empty.sdf")
        assert len(df) == 0
        assert df.schema["Molecule"].ext_name() == "rdmolecule"

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileError):
            rdpl.read_sdf(tmp_path / "missing.sdf")

    def test_gzip(self, tmp_path):
        target = tmp_path / "sample.sdf.gz"
        with open(FIXTURES_DIR / "sample.sdf", "rb") as src, gzip.open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        assert rdpl.read_sdf(target)["Title"].to_list() == ["ethanol", "benzene"]

    def test_unreadable_record_is_skipped(self, tmp_path):
        good = Chem.MolToMolBlock(make_mol("CCO", "ok")) + "$$$$\n"
        # A pentavalent carbon writes fine unsanitized but fails sanitization on reading.
        bad = Chem.MolToMolBlock(Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False)) + "$$$$\n"
        path = tmp_path / "mixed.sdf"
        path.write_text(good + bad + good)
        assert rdpl.read_sdf(path)["Title"].to_list() == ["ok", "ok"]

    def test_reader_options_reach_the_supplier(self, tmp_path):
        path = tmp_path / "h.sdf"
        path.write_text(Chem.MolToMolBlock(Chem.AddHs(make_mol("CCO", "eth"))) + "$$$$\n")
        assert rdpl.read_sdf(path)["Molecule"][0].GetNumAtoms() == 3
        assert rdpl.read_sdf(path, reader_options={"removeHs": False})["Molecule"][0].GetNumAtoms() == 9


class TestReadSDFTagCollisions:
    """SD tags named like a generated column are renamed, never replaced (as in rdpandas)."""

    def test_tags_named_like_generated_columns_are_renamed(self, tmp_path, caplog):
        path = tmp_path / "c.sdf"
        path.write_text(_sd_record("CCO", "eth", Title="tag title", Molecule="tag molecule"))
        df = rdpl.read_sdf(path)
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
        assert df["Title"].to_list() == ["eth"]
        assert df["Title (SD tag)"].to_list() == ["tag title"]
        assert df["Molecule (SD tag)"].to_list() == ["tag molecule"]
        assert "SD tag 'Title'" in caplog.text and "'Title (SD tag)'" in caplog.text
        assert "SD tag 'Molecule'" in caplog.text

    def test_custom_column_names_are_protected(self, tmp_path):
        path = tmp_path / "c.sdf"
        path.write_text(_sd_record("CCO", "eth", Mol="m", Name="n"))
        df = rdpl.read_sdf(path, molecule_column="Mol", title_column="Name")
        assert df["Name"].to_list() == ["eth"]
        assert df["Mol (SD tag)"].to_list() == ["m"]
        assert df["Name (SD tag)"].to_list() == ["n"]

    def test_renamed_tag_skips_names_already_taken(self, tmp_path):
        path = tmp_path / "c.sdf"
        path.write_text(_sd_record("CCO", "eth", **{"Title": "a", "Title (SD tag)": "b"}))
        df = rdpl.read_sdf(path)
        assert df["Title (SD tag)"].to_list() == ["b"]
        assert df["Title (SD tag 2)"].to_list() == ["a"]

    def test_numeric_columns_follow_the_renamed_tag(self, tmp_path):
        path = tmp_path / "c.sdf"
        path.write_text(_sd_record("CCO", "eth", Title="1.5"))
        df = rdpl.read_sdf(path, numeric_columns=["Title"])
        assert df["Title"].to_list() == ["eth"]
        assert df["Title (SD tag)"].to_list() == [1.5]

    def test_empty_title_tag_is_dropped_without_a_warning(self, tmp_path, caplog):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "first", Title="", other="1"))
        with caplog.at_level("WARNING"):
            df = rdpl.read_sdf(path)
        assert "collides" not in caplog.text
        assert df.columns == ["Molecule", "Title", "other"]

    def test_title_tag_equal_to_the_title_is_dropped(self, tmp_path, caplog):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "first", Title="first", other="1"))
        with caplog.at_level("WARNING"):
            df = rdpl.read_sdf(path)
        assert "collides" not in caplog.text
        assert df.columns == ["Molecule", "Title", "other"]

    def test_title_tag_with_other_values_still_collides(self, tmp_path, caplog):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "first", Title="x", other="1"))
        with caplog.at_level("WARNING"):
            df = rdpl.read_sdf(path)
        assert "collides" in caplog.text
        assert df["Title (SD tag)"].to_list() == ["x"]
        assert df["Title"].to_list() == ["first"]

    def test_a_redundant_tag_named_by_the_numeric_option_is_kept(self, tmp_path):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "first", Title="", other="1"))
        df = rdpl.read_sdf(path, numeric_columns=["Title"])
        assert "Title (SD tag)" in df.columns
        assert df["Title"].to_list() == ["first"]

    def test_a_redundant_tag_named_by_usecols_is_kept(self, tmp_path):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "first", Title="", other="1"))
        df = rdpl.read_sdf(path, usecols=["Title"])
        assert "Title (SD tag)" in df.columns

    def test_a_generator_for_numeric_columns_is_read_once(self, tmp_path):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "eth", x="1.5"))
        df = rdpl.read_sdf(path, numeric_columns=(c for c in ["x"]))
        assert df["x"].to_list() == [1.5]

    def test_a_generator_for_usecols_keeps_a_redundant_named_tag(self, tmp_path):
        path = tmp_path / "t.sdf"
        path.write_text(_sd_record("CCO", "first", Title="", other="1"))
        df = rdpl.read_sdf(path, usecols=(c for c in ["Title"]))
        assert "Title (SD tag)" in df.columns
        assert df["Title"].to_list() == ["first"]

    @pytest.mark.parametrize("kwargs", [{"no_title": True}, {"title_column": None}])
    def test_without_a_title_column_the_title_tag_keeps_its_name(self, tmp_path, kwargs):
        path = tmp_path / "c.sdf"
        path.write_text(_sd_record("CCO", "eth", Title="tag title"))
        df = rdpl.read_sdf(path, **kwargs)
        assert df["Title"].to_list() == ["tag title"]
        assert "Title (SD tag)" not in df.columns

    def test_numeric_molecule_column_raises(self):
        with pytest.raises(KeyError, match="molecule column"):
            rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", numeric_columns=["Molecule"])


class TestReadSDFRecordDecoding:
    def test_record_with_undecodable_title_is_skipped(self, tmp_path, caplog):
        good = _sd_record("CCO", "ok").encode()
        bad = _sd_record("CCN", "TITLE").encode().replace(b"TITLE", b"caf\xe9")
        path = tmp_path / "latin1.sdf"
        path.write_bytes(good + bad + good)
        assert rdpl.read_sdf(path)["Title"].to_list() == ["ok", "ok"]
        assert "UTF-8" in caplog.text

    def test_rdkit_parse_errors_are_not_printed(self, tmp_path, capfd):
        bad = Chem.MolToMolBlock(Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False)) + "$$$$\n"
        path = tmp_path / "bad.sdf"
        path.write_text(bad)
        assert rdpl.read_sdf(path).height == 0
        assert "valence" not in capfd.readouterr().err


class TestReadSMI:
    def test_reads_smiles_and_titles(self):
        df = rdpl.read_smi(FIXTURES_DIR / "sample.smi")
        assert df["Title"].to_list() == ["ethanol", "benzene", "acetic_acid"]
        assert Chem.MolToSmiles(df["Molecule"][1]) == "c1ccccc1"
        assert df["Molecule"][0].GetProp("_Name") == "ethanol"

    def test_no_title(self):
        df = rdpl.read_smi(FIXTURES_DIR / "sample.smi", no_title=True)
        assert "Title" not in df.columns
        assert not df["Molecule"][0].HasProp("_Name")

    def test_invalid_line_skipped(self, tmp_path):
        path = tmp_path / "bad.smi"
        path.write_text("CCO a\nnot_smiles b\nc1ccccc1 c\n")
        assert rdpl.read_smi(path)["Title"].to_list() == ["a", "c"]

    def test_title_with_spaces_and_missing_title(self, tmp_path):
        path = tmp_path / "t.smi"
        path.write_text("CCO  a long\ttitle \nCCN\n")
        df = rdpl.read_smi(path)
        assert df["Title"].to_list() == ["a long\ttitle", ""]
        assert not df["Molecule"][1].HasProp("_Name")

    def test_cxsmiles_extension_is_not_part_of_the_title(self, tmp_path):
        path = tmp_path / "cx.smi"
        path.write_text("CCO |$A;;$| the title\n")
        df = rdpl.read_smi(path, reader_options={"allowCXSMILES": True})
        assert df["Title"].to_list() == ["the title"]

    def test_undecodable_line_skipped(self, tmp_path):
        path = tmp_path / "latin1.smi"
        path.write_bytes(b"CCO a\nCCN caf\xe9\nCCC c\n")
        assert rdpl.read_smi(path)["Title"].to_list() == ["a", "c"]

    def test_gzip(self, tmp_path):
        path = tmp_path / "s.smi.gz"
        with gzip.open(path, "wt") as handle:
            handle.write("CCO ethanol\n")
        assert rdpl.read_smi(path)["Title"].to_list() == ["ethanol"]

    def test_empty_file_keeps_dtypes(self, tmp_path):
        path = tmp_path / "empty.smi"
        path.write_text("")
        df = rdpl.read_smi(path)
        assert df.height == 0
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
        assert df.schema["Title"] == pl.String

    def test_unknown_reader_option_raises_on_an_empty_file(self, tmp_path):
        path = tmp_path / "empty.smi"
        path.write_text("")
        with pytest.raises(TypeError, match="bogus"):
            rdpl.read_smi(path, reader_options={"bogus": True})


def _gzip_copy(source: Path, target: Path) -> Path:
    with open(source, "rb") as src, gzip.open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


class TestReaderFormatFromExtension:
    """The extension picks the parser, as oemolistream does in oepolars."""

    def test_read_sdf_reads_a_smiles_file(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.smi")
        assert df.columns == ["Molecule", "Title"]
        assert df["Title"].to_list() == ["ethanol", "benzene", "acetic_acid"]
        assert Chem.MolToSmiles(df["Molecule"][1]) == "c1ccccc1"

    def test_read_sdf_reads_a_gzipped_smiles_file(self, tmp_path):
        path = _gzip_copy(FIXTURES_DIR / "sample.smi", tmp_path / "s.smi.gz")
        assert rdpl.read_sdf(path)["Title"].to_list() == ["ethanol", "benzene", "acetic_acid"]

    def test_read_smi_reads_an_sd_file_without_sd_columns(self):
        df = rdpl.read_smi(FIXTURES_DIR / "sample.sdf")
        assert df.columns == ["Molecule", "Title"]
        assert df["Title"].to_list() == ["ethanol", "benzene"]
        assert df["Molecule"][0].GetProp("MW") == "46.07"

    def test_read_smi_reads_a_gzipped_sd_file(self, tmp_path):
        path = _gzip_copy(FIXTURES_DIR / "sample.sdf", tmp_path / "s.sdf.gz")
        assert rdpl.read_smi(path)["Title"].to_list() == ["ethanol", "benzene"]

    @pytest.mark.parametrize("suffix", [".sd", ".mol"])
    def test_read_smi_reads_other_sd_extensions(self, tmp_path, suffix):
        path = tmp_path / f"s{suffix}"
        shutil.copyfile(FIXTURES_DIR / "sample.sdf", path)
        assert rdpl.read_smi(path)["Title"].to_list() == ["ethanol", "benzene"]

    @pytest.mark.parametrize("suffix", [".ism", ".can", ".smiles"])
    def test_read_sdf_reads_other_smiles_extensions(self, tmp_path, suffix):
        path = tmp_path / f"s{suffix}"
        shutil.copyfile(FIXTURES_DIR / "sample.smi", path)
        assert rdpl.read_sdf(path).height == 3

    def test_cxsmiles_extension_enables_cxsmiles(self, tmp_path):
        path = tmp_path / "s.cxsmiles"
        path.write_text("CCO |$A;;$| the title\n")
        df = rdpl.read_sdf(path)
        assert df["Title"].to_list() == ["the title"]
        assert df["Molecule"][0].GetAtomWithIdx(0).GetProp("atomLabel") == "A"

    def test_sd_only_options_are_ignored_by_the_smiles_parser(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.smi", usecols=["MW"], numeric_columns=["MW"])
        assert df.columns == ["Molecule", "Title"]

    def test_read_sdf_reader_options_go_to_the_smiles_parser(self, tmp_path):
        path = tmp_path / "cx.smi"
        path.write_text("CCO |$A;;$| the title\n")
        df = rdpl.read_sdf(path, reader_options={"allowCXSMILES": True})
        assert df["Title"].to_list() == ["the title"]

    def test_read_sdf_unknown_smiles_option_raises_on_an_empty_file(self, tmp_path):
        path = tmp_path / "empty.smi"
        path.write_text("")
        with pytest.raises(TypeError, match="bogus"):
            rdpl.read_sdf(path, reader_options={"bogus": True})

    def test_read_smi_reader_options_go_to_the_sd_supplier(self, tmp_path):
        path = tmp_path / "h.sdf"
        path.write_text(Chem.MolToMolBlock(Chem.AddHs(make_mol("CCO", "eth"))) + "$$$$\n")
        assert rdpl.read_smi(path, reader_options={"removeHs": False, "strictParsing": False})[
            "Molecule"][0].GetNumAtoms() == 9

    @pytest.mark.parametrize("name", ["s.txt", "s.csv", "s.pdb", "s.mol2", "s.inchi", "s.oeb", "s"])
    def test_read_sdf_keeps_sdf_for_other_extensions(self, tmp_path, name):
        path = tmp_path / name
        shutil.copyfile(FIXTURES_DIR / "sample.sdf", path)
        assert rdpl.read_sdf(path)["MW"].to_list() == ["46.07", "78.11"]

    @pytest.mark.parametrize("name", ["s.txt", "s.csv.gz", "s.pdb", "s.mol2", "s.rdkit", "s.oeb", "s"])
    def test_read_smi_keeps_smiles_for_other_extensions(self, tmp_path, name):
        path = tmp_path / name
        if name.endswith(".gz"):
            _gzip_copy(FIXTURES_DIR / "sample.smi", path)
        else:
            shutil.copyfile(FIXTURES_DIR / "sample.smi", path)
        assert rdpl.read_smi(path)["Title"].to_list() == ["ethanol", "benzene", "acetic_acid"]


class TestReaderColumnNames:
    @pytest.mark.parametrize("reader, fixture", [(rdpl.read_sdf, "sample.sdf"), (rdpl.read_smi, "sample.smi")])
    def test_equal_molecule_and_title_columns_raise(self, reader, fixture):
        with pytest.raises(ValueError, match="molecule_column.*title_column"):
            reader(FIXTURES_DIR / fixture, molecule_column="X", title_column="X")

    @pytest.mark.parametrize("reader", [rdpl.read_sdf, rdpl.read_smi])
    def test_equal_columns_raise_before_reading(self, reader, tmp_path):
        with pytest.raises(ValueError, match="molecule_column.*title_column"):
            reader(tmp_path / "missing.sdf", molecule_column="Title")

    @pytest.mark.parametrize("reader, fixture", [(rdpl.read_sdf, "sample.sdf"), (rdpl.read_smi, "sample.smi")])
    def test_equal_columns_without_titles_are_allowed(self, reader, fixture):
        df = reader(FIXTURES_DIR / fixture, molecule_column="X", title_column="X", no_title=True)
        assert df.columns[0] == "X"
        assert df.schema["X"].ext_name() == "rdmolecule"


class TestReadMoleculeCSV:
    def test_converts_smiles_column(self):
        df = rdpl.read_molecule_csv(FIXTURES_DIR / "sample.csv", smiles_column="smiles")
        assert "smiles" not in df.columns
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
        assert df["name"].to_list() == ["ethanol", "benzene", "acetic_acid"]

    def test_keep_smiles(self):
        df = rdpl.read_molecule_csv(FIXTURES_DIR / "sample.csv", smiles_column="smiles", drop_smiles=False)
        assert "smiles" in df.columns

    def test_unparsable_smiles_gives_null(self, tmp_path):
        path = tmp_path / "x.csv"
        path.write_text("smiles,name\nCCO,a\nnot_smiles,b\n")
        assert rdpl.read_molecule_csv(path, smiles_column="smiles")["Molecule"].to_list()[1] is None

    def test_csv_kwargs_pass_through(self, tmp_path):
        path = tmp_path / "x.tsv"
        path.write_text("smiles\tname\nCCO\ta\n")
        df = rdpl.read_molecule_csv(path, smiles_column="smiles", separator="\t")
        assert df["name"].to_list() == ["a"]

    def test_header_only_file_keeps_the_molecule_dtype(self, tmp_path):
        path = tmp_path / "h.csv"
        path.write_text("smiles,name\n")
        df = rdpl.read_molecule_csv(path, smiles_column="smiles")
        assert df.height == 0
        assert df.schema["Molecule"].ext_name() == "rdmolecule"

    def test_unknown_reader_option_raises_on_a_header_only_file(self, tmp_path):
        path = tmp_path / "h.csv"
        path.write_text("smiles,name\n")
        with pytest.raises(TypeError, match="bogus"):
            rdpl.read_molecule_csv(path, smiles_column="smiles", reader_options={"bogus": True})


class TestReadParquet:
    def test_reads_binary_molecule_columns(self, tmp_path):
        path = tmp_path / "m.parquet"
        mols = [make_mol("CCO", "ethanol", MW="46.07"), None]
        pl.DataFrame({"Molecule": pl.Series([mol_to_bytes(m) for m in mols], dtype=pl.Binary)}).write_parquet(path)
        df = rdpl.read_parquet(path, molecule_columns=["Molecule"])
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
        assert df["Molecule"][0].GetProp("_Name") == "ethanol"
        assert df["Molecule"][0].GetProp("MW") == "46.07"
        assert df["Molecule"].to_list()[1] is None

    def test_molecule_columns_required(self, tmp_path):
        with pytest.raises(ValueError, match="molecule_columns"):
            rdpl.read_parquet(tmp_path / "m.parquet")

    def test_missing_column(self, tmp_path):
        path = tmp_path / "m.parquet"
        pl.DataFrame({"a": [1]}).write_parquet(path)
        with pytest.raises(KeyError):
            rdpl.read_parquet(path, molecule_columns=["Molecule"])
