import sys
from datetime import UTC, datetime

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


def _nullable_columns() -> dict[str, pd.Series]:
    return {
        "int": pd.Series([1, pd.NA], dtype="Int64"),
        "bool": pd.Series([True, pd.NA], dtype="boolean"),
        "str": pd.Series(["x", pd.NA], dtype="string"),
        "cat": pd.Series(["a", None], dtype="category"),
        "when": pd.Series([pd.Timestamp("2024-01-01"), pd.NaT]),
        "utc": pd.Series([pd.Timestamp("2024-01-01", tz="UTC"), pd.NaT]),
    }


_NULLABLE_EXPECTED = {
    "int": (pl.Int64, [1, None]),
    "bool": (pl.Boolean, [True, None]),
    "str": (pl.String, ["x", None]),
    # Categorical with pyarrow installed, String without it; the values match either way.
    "cat": (None, ["a", None]),
    "when": (pl.Datetime, [datetime(2024, 1, 1), None]),
    "utc": (pl.Datetime, [datetime(2024, 1, 1, tzinfo=UTC), None]),
}


class TestFromPandasNullableColumns:
    @pytest.mark.parametrize("name", list(_NULLABLE_EXPECTED))
    def test_nullable_column(self, name):
        out = rdpl.from_pandas(pd.DataFrame({name: _nullable_columns()[name]}))
        dtype, values = _NULLABLE_EXPECTED[name]
        if dtype is not None:
            assert out.schema[name].base_type() == dtype
        assert out[name].to_list() == values

    def test_all_nullable_columns_keep_their_order(self):
        out = rdpl.from_pandas(pd.DataFrame(_nullable_columns()))
        assert out.columns == list(_NULLABLE_EXPECTED)
        assert [out[c].to_list() for c in out.columns] == [v for _, v in _NULLABLE_EXPECTED.values()]

    def test_missing_strings_and_floats_become_null(self):
        frame = pd.DataFrame({"s": ["x", None], "f": [1.5, float("nan")]})
        out = rdpl.from_pandas(frame)
        assert out["s"].to_list() == ["x", None]
        assert out["f"].to_list() == [1.5, None]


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

    def test_nullable_columns_beside_a_molecule_column(self, rdpd):
        columns = _nullable_columns()
        frame = pd.DataFrame({
            "int": columns["int"],
            "mol": pd.Series([make_mol("CCO", "ethanol"), None], dtype=rdpd.MoleculeDtype()),
            "str": columns["str"],
            "cat": columns["cat"],
            "bool": columns["bool"],
            "when": columns["when"],
        })
        out = rdpl.from_pandas(frame)
        assert out.columns == ["int", "mol", "str", "cat", "bool", "when"]
        assert out.schema["mol"].ext_name() == "rdmolecule"
        assert out["mol"][0].GetProp("_Name") == "ethanol"
        for name in ("int", "str", "cat", "bool", "when"):
            assert out[name].to_list() == _NULLABLE_EXPECTED[name][1]
