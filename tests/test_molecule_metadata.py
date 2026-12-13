import polars as pl

import rdpolars as rdpl
from tests._util import make_mol


class TestMoleculeMetadata:
    def test_metadata_is_dict_and_persists_on_same_series(self):
        s = pl.Series("mol", [make_mol("CCO")], dtype=rdpl.MoleculeType())
        s.chem.metadata["highlight"] = "c1ccccc1"
        assert s.chem.metadata["highlight"] == "c1ccccc1"

    def test_metadata_is_per_series(self):
        a = pl.Series("mol", [make_mol("CCO")], dtype=rdpl.MoleculeType())
        b = pl.Series("mol", [make_mol("CCO")], dtype=rdpl.MoleculeType())
        a.chem.metadata["k"] = 1
        assert "k" not in b.chem.metadata

    def test_deepcopy_copies_metadata(self):
        s = pl.Series("mol", [make_mol("CCO")], dtype=rdpl.MoleculeType())
        s.chem.metadata["k"] = {"nested": 1}
        copied = s.chem.deepcopy()
        assert copied.chem.metadata == {"k": {"nested": 1}}
        assert copied.chem.metadata["k"] is not s.chem.metadata["k"]

    def test_metadata_is_released_with_the_series(self):
        """Entries go away when the Series is collected, so a reused id() never sees stale metadata."""
        import gc

        from rdpolars.namespaces.series import _series_metadata

        # polars caches the accessor on the Series, so a Series that used .chem is in a reference cycle and
        # is freed only by the cycle collector; earlier tests' Series must be collected before the baseline.
        gc.collect()
        before = len(_series_metadata)
        s = pl.Series("mol", [make_mol("CCO")], dtype=rdpl.MoleculeType())
        s.chem.metadata["k"] = 1
        assert len(_series_metadata) == before + 1
        del s
        gc.collect()
        assert len(_series_metadata) == before
        fresh = pl.Series("mol", [make_mol("CCO")], dtype=rdpl.MoleculeType())
        assert fresh.chem.metadata == {}
