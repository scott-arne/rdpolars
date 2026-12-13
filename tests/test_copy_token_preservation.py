import polars as pl

import rdpolars as rdpl
from tests._util import make_mol


def _mols(n):
    return [make_mol("CCO") for _ in range(n)]


def test_deepcopy_preserves_molecule_token():
    s = pl.Series("mol", _mols(2), dtype=rdpl.MoleculeType("tok"))
    copied = s.chem.deepcopy()
    assert copied.chem.token == "tok"
    assert copied[0] is not s[0]


def test_deepcopy_preserves_no_token():
    assert pl.Series("mol", _mols(1), dtype=rdpl.MoleculeType()).chem.deepcopy().chem.token is None


def test_copy_molecules_preserves_token():
    s = pl.Series("mol", _mols(2), dtype=rdpl.MoleculeType("keep"))
    assert s.chem.copy_molecules().chem.token == "keep"


def test_deepcopy_preserves_query_and_fingerprint_tokens():
    q = pl.Series("q", [make_mol("C")], dtype=rdpl.QueryType("qt"))
    assert q.chem.deepcopy().chem.token == "qt"
    fps = pl.Series("mol", _mols(1), dtype=rdpl.MoleculeType()).chem.create_fingerprints("path", 64, 0, 4)
    tokened = pl.Series("fp", fps.to_list(), dtype=rdpl.FingerprintType("ft"))
    assert tokened.chem.deepcopy().chem.token == "ft"
