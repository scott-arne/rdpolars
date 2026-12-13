"""F4 parameter-compatibility rows for readers, Parquet and from_pandas (spec F4, G4)."""

from pathlib import Path

import polars as pl
import pytest

import rdpolars as rdpl
from rdpolars import util
from rdpolars.exceptions import UnsupportedOptionError

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestF4ReaderWriterFlavorReaders:
    """flavor on readers accepts only None; RDKit settings go in reader_options."""

    @pytest.mark.parametrize("flavor", [0, 1, "default"])
    def test_read_sdf_flavor_raises(self, flavor):
        with pytest.raises(UnsupportedOptionError, match="reader_options"):
            rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", flavor=flavor)

    def test_scan_sdf_flavor_raises(self):
        with pytest.raises(UnsupportedOptionError, match="flavor"):
            rdpl.scan_sdf(FIXTURES_DIR / "sample.sdf", flavor=1)

    def test_none_reads(self):
        assert rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", flavor=None).height == 2


class TestF4SdData:
    """SD tags become molecule properties and columns; sd_data and usecols filter the columns."""

    def test_tags_are_properties_and_columns(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf")
        assert df["Molecule"][0].GetProp("MW") == "46.07"
        assert {"MW", "LogP"} <= set(df.columns)

    def test_sd_data_false(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", sd_data=False)
        assert set(df.columns) == {"Molecule", "Title"}

    def test_usecols(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", usecols=["MW"])
        assert "MW" in df.columns and "LogP" not in df.columns


class TestF4Title:
    """Titles are the _Name property; no_title clears it."""

    def test_title_column_none_keeps_name(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", title_column=None)
        assert "Title" not in df.columns
        assert df["Molecule"][0].GetProp("_Name") == "ethanol"

    def test_no_title_clears_name(self):
        df = rdpl.read_sdf(FIXTURES_DIR / "sample.sdf", no_title=True)
        assert "Title" not in df.columns
        assert not df["Molecule"][0].HasProp("_Name")


class TestF4ParquetRead:
    """Parquet molecule columns hold Mol.ToBinary(); oepolars (OEB) bytes are not readable."""

    def test_openeye_bytes_read_as_null(self, tmp_path):
        path = tmp_path / "oe.parquet"
        pl.DataFrame({"Molecule": pl.Series([b"\x00OEB-like bytes"], dtype=pl.Binary)}).write_parquet(path)
        assert rdpl.read_parquet(path, molecule_columns=["Molecule"])["Molecule"].to_list() == [None]


class TestF4FromPandas:
    """from_pandas converts rdpandas columns by dtype class, fingerprint columns included."""

    def test_fingerprint_column(self):
        rdpd = pytest.importorskip("rdpandas")
        import pandas as pd
        from rdkit import DataStructs

        fp = DataStructs.ExplicitBitVect(8)
        out = rdpl.from_pandas(pd.DataFrame({"fp": pd.Series([fp], dtype=rdpd.FingerprintDtype())}))
        assert out.schema["fp"].ext_name() == "rdfingerprint"


class TestF4OpenEyeOnlyFunctions:
    """OEB, OEDB, OEDU and design-unit functions (generic_data, sd_prefix, mask, ...) have no counterpart."""

    @pytest.mark.parametrize(
        "name",
        ["read_oeb", "read_oedb", "read_oedu", "scan_oeb", "scan_oedb", "scan_oedu", "DesignUnitType"],
    )
    def test_top_level_absent(self, name):
        assert not hasattr(rdpl, name)

    def test_get_oeformat_renamed(self):
        assert not hasattr(util, "get_oeformat")
        assert hasattr(util, "get_format")
