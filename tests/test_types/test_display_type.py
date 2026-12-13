import polars as pl
import pytest

import rdpolars as rdpl
from rdpolars.types.display import _copy_display
from tests._util import FakeDisplay, make_mol


class TestDisplayType:
    def test_registered_name(self):
        assert rdpl.DisplayType().ext_name() == "rddisplay"

    def test_protocol_accepts_duck_typed_display(self):
        assert isinstance(FakeDisplay(make_mol("CCO")), rdpl.MolDisplay)

    def test_protocol_rejects_plain_object(self):
        assert not isinstance(object(), rdpl.MolDisplay)

    def test_copy_display(self):
        disp = FakeDisplay(make_mol("CCO"), 300, 200)
        copied = _copy_display(disp)
        assert copied is not disp
        assert (copied.width, copied.height) == (300, 200)

    def test_copy_display_none(self):
        assert _copy_display(None) is None

    def test_copy_display_rejects_non_protocol_objects(self):
        with pytest.raises(TypeError, match="MolDisplay"):
            _copy_display(object())

    def test_series(self):
        s = pl.Series("d", [FakeDisplay(make_mol("CCO")), None], dtype=rdpl.DisplayType())
        assert s.dtype.ext_name() == "rddisplay"
