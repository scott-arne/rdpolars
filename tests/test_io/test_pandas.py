import sys

import pandas as pd
import polars as pl
import pytest

import rdpolars as rdpl
from tests._util import make_mol


class TestFromPandasPlainFrames:
    def test_regular_columns(self):
        out = rdpl.from_pandas(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
        assert out["a"].to_list() == [1, 2]
        assert out["b"].to_list() == ["x", "y"]

    def test_object_column_without_rdpandas_dtype_is_not_converted(self):
        out = rdpl.from_pandas(pd.DataFrame({"m": pd.Series([make_mol("CCO")], dtype=object)}))
        assert out.schema["m"] == pl.Object

    def test_does_not_import_rdpandas(self):
        if "rdpandas" in sys.modules:
            pytest.skip("rdpandas already imported in this process")
        rdpl.from_pandas(pd.DataFrame({"a": [1]}))
        assert "rdpandas" not in sys.modules

    def test_duplicate_column_labels_raise(self):
        frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with pytest.raises(ValueError, match="duplicate"):
            rdpl.from_pandas(frame)


class TestFromPandasRDPandasColumns:
    @pytest.fixture
    def rdpd(self):
        return pytest.importorskip("rdpandas")

    def test_converts_each_dtype_with_copies(self, rdpd):
        from rdkit import DataStructs

        from tests._util import FakeDisplay

        mol = make_mol("CCO", "ethanol")
        fp = DataStructs.ExplicitBitVect(16)
        fp.SetBit(3)
        frame = pd.DataFrame({
            "mol": pd.Series([mol, None], dtype=rdpd.MoleculeDtype()),
            "query": pd.Series([make_mol("C"), None], dtype=rdpd.QueryDtype()),
            "disp": pd.Series([FakeDisplay(mol), None], dtype=rdpd.DisplayDtype()),
            "fp": pd.Series([fp, None], dtype=rdpd.FingerprintDtype()),
        })
        out = rdpl.from_pandas(frame)
        assert [out.schema[c].ext_name() for c in out.columns] == ["rdmolecule", "rdquery", "rddisplay", "rdfingerprint"]
        assert out["mol"][0] is not mol and out["mol"][0].GetProp("_Name") == "ethanol"
        assert out["fp"][0] == fp and out["fp"][0] is not fp
        assert out["mol"].to_list()[1] is None
