import polars as pl
import pytest

import rdpolars as rdpl
from rdpolars import extensions


def test_register_methods_and_overwrite_guard():
    def greet(self):
        return f"hello {self._series.name}"

    extensions.register_series_method("rd_greet_probe", greet)
    s = pl.Series("m", [], dtype=rdpl.MoleculeType())
    assert s.chem.rd_greet_probe() == "hello m"
    with pytest.raises(ValueError):
        extensions.register_series_method("rd_greet_probe", greet)
    extensions.register_series_method("rd_greet_probe", lambda self: "again", overwrite=True)
    assert s.chem.rd_greet_probe() == "again"

    def width(self):
        return self._df.width

    extensions.register_dataframe_method("rd_width_probe", width)
    assert pl.DataFrame({"a": [1]}).chem.rd_width_probe() == 1


def test_chem_namespace_errors():
    chem_error, mixed_error = rdpl.chem_namespace_errors("polars")
    assert issubclass(mixed_error, chem_error)
    assert issubclass(mixed_error, TypeError)


class TestProviderMethodGuard:
    """As in oepolars, registering a name rdpolars defines needs overwrite=True."""

    @staticmethod
    def _unregister(kind, name):
        from rdpolars import _chem_namespace

        state = _chem_namespace._state("polars", "chem", create=False)
        if state is not None:
            state["methods"][kind].pop(name, None)

    def test_series_method_without_overwrite_raises(self):
        with pytest.raises(ValueError, match="already defines 'to_smiles'"):
            extensions.register_series_method("to_smiles", lambda self: "stub")

    def test_dataframe_method_without_overwrite_raises(self):
        with pytest.raises(ValueError, match="already defines 'filter_valid'"):
            extensions.register_dataframe_method("filter_valid", lambda self: "stub")

    def test_overwrite_replaces_the_provider_method(self):
        s = pl.Series("m", ["CCO"]).chem.as_molecule()
        df = pl.DataFrame({"m": s})
        try:
            extensions.register_series_method("to_smiles", lambda self: "stub", overwrite=True)
            extensions.register_dataframe_method("filter_valid", lambda self: "stub", overwrite=True)
            assert s.chem.to_smiles() == "stub"
            assert df.chem.filter_valid() == "stub"
        finally:
            self._unregister("series", "to_smiles")
            self._unregister("dataframe", "filter_valid")
        assert s.chem.to_smiles().to_list() == ["CCO"]
