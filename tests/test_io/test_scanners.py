from pathlib import Path

import polars as pl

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

    def test_scan_molecule_csv(self):
        df = rdpl.scan_molecule_csv(FIXTURES_DIR / "sample.csv", smiles_column="smiles").collect()
        assert df.schema["Molecule"].ext_name() == "rdmolecule"

    def test_scan_parquet(self, tmp_path):
        path = tmp_path / "m.parquet"
        pl.DataFrame({"Molecule": pl.Series([mol_to_bytes(make_mol("CCO"))], dtype=pl.Binary)}).write_parquet(path)
        df = rdpl.scan_parquet(path, molecule_columns=["Molecule"]).collect()
        assert df.schema["Molecule"].ext_name() == "rdmolecule"
