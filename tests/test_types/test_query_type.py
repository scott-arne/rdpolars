import polars as pl
import pytest
from rdkit import Chem

import rdpolars as rdpl
from rdpolars.types.query import _coerce_query, _copy_query, _parse_query_string
from tests._util import make_mol


class TestQueryType:
    def test_registered_name(self):
        assert rdpl.QueryType().ext_name() == "rdquery"

    def test_parse_smarts(self):
        query = _parse_query_string("[#6]-[#8]")
        assert isinstance(query, Chem.Mol)
        assert make_mol("CCO").HasSubstructMatch(query)

    def test_invalid_smarts_returns_none(self):
        assert _parse_query_string("[C;") is None

    def test_coerce_molecule_copies(self):
        mol = make_mol("CCO")
        query = _coerce_query(mol)
        assert query is not mol
        assert Chem.MolToSmiles(query) == Chem.MolToSmiles(mol)

    @pytest.mark.parametrize("missing", [None, float("nan")])
    def test_coerce_missing(self, missing):
        assert _coerce_query(missing) is None

    def test_coerce_rejects_other_types(self):
        with pytest.raises(TypeError):
            _coerce_query(3)

    def test_coerce_rejects_openeye_objects(self):
        fake = type("OEQMol", (), {"__module__": "oechem"})()
        with pytest.raises(TypeError, match="OpenEye"):
            _coerce_query(fake)

    def test_copy_query_no_title(self):
        query = _parse_query_string("[#6]")
        query.SetProp("_Name", "carbon")
        assert not _copy_query(query, no_title=True).HasProp("_Name")

    def test_series(self):
        s = pl.Series("q", [_parse_query_string("[#6]"), None], dtype=rdpl.QueryType("t"))
        assert s.dtype.ext_name() == "rdquery" and s.dtype.token == "t"
