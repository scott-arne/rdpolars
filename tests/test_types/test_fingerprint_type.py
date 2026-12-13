import polars as pl
from rdkit.Chem import rdFingerprintGenerator

import rdpolars as rdpl
from tests._util import make_mol


class TestFingerprintTypeCreation:
    def test_registered_name(self):
        assert rdpl.FingerprintType().ext_name() == "rdfingerprint"

    def test_token(self):
        """Spec G2 gives every rdpolars type the token mechanism, FingerprintType included."""
        assert rdpl.FingerprintType("fp").token == "fp"
        assert rdpl.FingerprintType().token is None

    def test_series_of_bit_vectors(self):
        fp = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=64).GetFingerprint(make_mol("CCO"))
        s = pl.Series("fp", [fp, None], dtype=rdpl.FingerprintType())
        assert s.dtype.ext_name() == "rdfingerprint"
        assert s.to_list()[0].GetNumBits() == 64
