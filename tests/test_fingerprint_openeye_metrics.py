"""F4 metric row: every rdpolars metric equals OpenEye's on identical bits."""

import pytest

oechem = pytest.importorskip("openeye.oechem")
oegraphsim = pytest.importorskip("openeye.oegraphsim")

from rdkit import DataStructs  # noqa: E402

from rdpolars import fingerprint as fpm  # noqa: E402

BIT_SETS = [((1, 5, 9, 20), (1, 5, 30)), ((0, 63), (0, 1, 2, 63)), ((10,), (11,))]
OPENEYE_FUNCTIONS = {"tanimoto": "OETanimoto", "dice": "OEDice", "cosine": "OECosine",
                     "euclidean": "OEEuclid", "manhattan": "OEManhattan"}


def _openeye_fp(bits):
    # OEGraphSim compares only fingerprints with a defined type, so build a real one and replace its bits.
    mol = oechem.OEGraphMol()
    oechem.OESmilesToMol(mol, "C")
    fp = oegraphsim.OEFingerPrint()
    oegraphsim.OEMakePathFP(fp, mol, 64, 0, 2, oegraphsim.OEFPAtomType_DefaultPathAtom,
                            oegraphsim.OEFPBondType_DefaultPathBond)
    fp.ClearBits()
    for i in bits:
        fp.SetBitOn(i)
    return fp


def _rdkit_fp(bits):
    fp = DataStructs.ExplicitBitVect(64)
    for i in bits:
        fp.SetBit(i)
    return fp


class TestF4MetricAgainstOpenEye:
    @pytest.mark.parametrize("metric", sorted(OPENEYE_FUNCTIONS))
    @pytest.mark.parametrize(("bits_a", "bits_b"), BIT_SETS)
    def test_metric_matches(self, metric, bits_a, bits_b):
        oe_value = getattr(oegraphsim, OPENEYE_FUNCTIONS[metric])(_openeye_fp(bits_a), _openeye_fp(bits_b))
        func, _ = fpm.get_comparison_metric(metric)
        assert func(_rdkit_fp(bits_a), _rdkit_fp(bits_b)) == pytest.approx(oe_value, abs=1e-6)

    @pytest.mark.parametrize(("bits_a", "bits_b"), BIT_SETS)
    def test_jaccard_matches_oepolars_formula(self, bits_a, bits_b):
        only_a, only_b, both, _ = oechem.OEGetBitCounts(_openeye_fp(bits_a), _openeye_fp(bits_b))
        union = only_a + only_b + both
        expected = (union - both) / union
        assert fpm.jaccard_distance(_rdkit_fp(bits_a), _rdkit_fp(bits_b)) == pytest.approx(expected)
