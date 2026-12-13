import gzip
import shutil
from pathlib import Path

import polars as pl
import pytest

import rdpolars as rdpl
from rdpolars.util import mol_to_bytes
from tests._util import make_mol

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


class TestScanners:
    def test_scan_sdf(self):
        lf = rdpl.scan_sdf(FIXTURES_DIR / "sample.sdf")
        assert isinstance(lf, pl.LazyFrame)
        assert lf.filter(pl.col("Title") == "benzene").collect()["Title"].to_list() == ["benzene"]

    def test_scan_smi(self):
        assert rdpl.scan_smi(FIXTURES_DIR / "sample.smi").collect().height == 3

    def test_scan_sdf_reads_a_smiles_file(self):
        assert rdpl.scan_sdf(FIXTURES_DIR / "sample.smi").collect()["Title"].to_list() == [
            "ethanol", "benzene", "acetic_acid"]

    def test_scan_smi_reads_an_sd_file(self):
        assert rdpl.scan_smi(FIXTURES_DIR / "sample.sdf").collect()["Title"].to_list() == ["ethanol", "benzene"]

    @pytest.mark.parametrize("scanner, source, target, titles", [
        (rdpl.scan_sdf, "sample.smi", "s.smi.gz", ["ethanol", "benzene", "acetic_acid"]),
        (rdpl.scan_smi, "sample.sdf", "s.sdf.gz", ["ethanol", "benzene"]),
    ])
    def test_scanners_read_gzipped_files_of_the_other_format(self, tmp_path, scanner, source, target, titles):
        path = tmp_path / target
        with open(FIXTURES_DIR / source, "rb") as src, gzip.open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        assert scanner(path).collect()["Title"].to_list() == titles

    @pytest.mark.parametrize("scanner, source, height", [
        (rdpl.scan_sdf, "sample.sdf", 2), (rdpl.scan_smi, "sample.smi", 3),
    ])
    def test_scanners_keep_their_format_for_unrecognised_extensions(self, tmp_path, scanner, source, height):
        path = tmp_path / "molecules.txt"
        shutil.copyfile(FIXTURES_DIR / source, path)
        assert scanner(path).collect().height == height

    @pytest.mark.parametrize("scanner, fixture", [(rdpl.scan_sdf, "sample.sdf"), (rdpl.scan_smi, "sample.smi")])
    def test_scanners_reject_equal_molecule_and_title_columns(self, scanner, fixture):
        with pytest.raises(ValueError, match="molecule_column.*title_column"):
            scanner(FIXTURES_DIR / fixture, molecule_column="X", title_column="X")

    def test_scan_molecule_csv(self):
        df = rdpl.scan_molecule_csv(FIXTURES_DIR / "sample.csv", smiles_column="smiles").collect()
        assert df.schema["Molecule"].ext_name() == "rdmolecule"

    def test_scan_parquet(self, tmp_path):
        path = tmp_path / "m.parquet"
        pl.DataFrame({"Molecule": pl.Series([mol_to_bytes(make_mol("CCO"))], dtype=pl.Binary)}).write_parquet(path)
        df = rdpl.scan_parquet(path, molecule_columns=["Molecule"]).collect()
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
