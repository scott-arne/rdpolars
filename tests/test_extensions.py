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
