import polars as pl
import pytest

import rdpolars as rdpl
from rdpolars.exceptions import LazyOperationError
from tests._util import make_mol


def _lazy():
    return pl.DataFrame([
        pl.Series("Molecule", [make_mol("CCO")], dtype=rdpl.MoleculeType()),
        pl.Series("n", [1]),
    ]).lazy()


class TestLazyFrameNamespace:
    def test_molecule_columns(self):
        lf = _lazy()
        assert lf.chem.has_molecule_columns() is True
        assert lf.chem.molecule_columns() == ["Molecule"]

    @pytest.mark.parametrize(
        ("method", "args"),
        [("to_smiles", ("Molecule",)), ("substructure_search", ("Molecule", "C")),
         ("substructure_filter", ("Molecule", "C")), ("filter_valid", ("Molecule",)),
         ("as_molecule", ("Molecule",)), ("as_query", ("Molecule",)), ("detect_molecule_columns", ())],
    )
    def test_eager_only_methods_raise(self, method, args):
        lf = _lazy()
        with pytest.raises(LazyOperationError, match="collect"):
            getattr(lf.chem, method)(*args)

    def test_filter_valid_without_columns_raises(self):
        with pytest.raises(LazyOperationError, match="collect"):
            _lazy().chem.filter_valid()
