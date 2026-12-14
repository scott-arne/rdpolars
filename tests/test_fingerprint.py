import math

import numpy as np
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from rdpolars import fingerprint as fpm
from tests._util import make_mol


def _bits(n, on):
    v = DataStructs.ExplicitBitVect(n)
    for i in on:
        v.SetBit(i)
    return v


class TestFingerprintMaker:
    def test_path_uses_topological_generator(self):
        make = fpm.fingerprint_maker("path", 2048, 1, 5)
        expected = rdFingerprintGenerator.GetRDKitFPGenerator(minPath=1, maxPath=5, fpSize=2048)
        mol = make_mol("c1ccccc1CCO")
        assert make(mol) == expected.GetFingerprint(mol)

    def test_path_min_distance_zero_maps_to_one(self):
        mol = make_mol("c1ccccc1CCO")
        assert fpm.fingerprint_maker("path", 1024, 0, 4)(mol) == fpm.fingerprint_maker("path", 1024, 1, 4)(mol)

    def test_none_means_path(self):
        mol = make_mol("CCO")
        assert fpm.fingerprint_maker(None, 512, 0, 4)(mol) == fpm.fingerprint_maker("path", 512, 0, 4)(mol)

    def test_circular_uses_morgan_radius(self):
        mol = make_mol("c1ccccc1CCO")
        expected = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048).GetFingerprint(mol)
        assert fpm.fingerprint_maker("Circular", 2048, 0, 3)(mol) == expected

    def test_maccs_has_167_bits(self):
        assert fpm.fingerprint_maker("maccs", 4096, 0, 4)(make_mol("CCO")).GetNumBits() == 167

    def test_maccs_rejects_fingerprint_options(self):
        with pytest.raises(TypeError, match="maccs"):
            fpm.fingerprint_maker("maccs", 4096, 0, 4, fingerprint_options={"useBondOrder": False})

    def test_unknown_type(self):
        with pytest.raises(KeyError, match="path / circular / maccs"):
            fpm.fingerprint_maker("atompair", 1024, 0, 4)


class TestMakeFingerprints:
    def test_nulls_and_empty_molecules_give_none(self):
        fps = list(fpm.make_fingerprints([make_mol("CCO"), None, Chem.Mol()], "path", 512, 0, 4))
        assert fps[0] is not None and fps[1] is None and fps[2] is None

    def test_non_molecule_raises(self):
        with pytest.raises(TypeError, match="str"):
            list(fpm.make_fingerprints(["CCO"], "path", 512, 0, 4))

    def test_desalt_uses_largest_fragment(self):
        salt = make_mol("CCO.[Na+].[Cl-]")
        [fp] = fpm.make_fingerprints([salt], "path", 512, 0, 4, desalt=True)
        assert fp == fpm.fingerprint_maker("path", 512, 0, 4)(make_mol("CCO"))

    def test_unsanitized_molecule_is_sanitized_on_a_copy(self):
        """A molecule read with sanitize=False gets the sanitized fingerprint, as in rdpandas."""
        raw = Chem.MolFromSmiles("C1=CC=CC=C1O", sanitize=False)
        [fp] = fpm.make_fingerprints([raw], "path", 1024, 0, 4, desalt=False)
        assert fp == fpm.fingerprint_maker("path", 1024, 0, 4)(make_mol("c1ccccc1O"))
        assert not raw.GetAtomWithIdx(0).GetIsAromatic()

    def test_molecule_failing_sanitization_gives_none(self):
        bad = Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False)
        fps = list(fpm.make_fingerprints([bad, make_mol("CCO")], "circular", 512, 0, 2))
        assert fps[0] is None and fps[1] is not None

    def test_numpy_fingerprints(self):
        arrays = fpm.make_numpy_fingerprints([make_mol("CCO"), None], "path", 256, 0, 4)
        assert arrays[0].dtype == bool and arrays[0].shape == (256,)
        assert arrays[1] is None


class TestNumpyConversion:
    def test_bit_positions(self):
        arr = fpm.to_numpy_fp(_bits(16, [0, 3, 15]))
        assert arr.tolist() == [i in (0, 3, 15) for i in range(16)]

    def test_hex_string_input(self):
        fp = _bits(64, [2, 40])
        assert fpm.to_numpy_fp(fpm.to_hex_string(fp)).nonzero()[0].tolist() == [2, 40]

    def test_none(self):
        assert fpm.to_numpy_fp(None) is None

    def test_wrong_type(self):
        with pytest.raises(TypeError):
            fpm.to_numpy_fp(3)

    def test_fp_info_accepts_only_none(self):
        """fp_info keeps its oepolars name and position and accepts only its neutral value"""
        from rdpolars.exceptions import UnsupportedOptionError

        assert fpm.to_numpy_fp(_bits(8, [1]), None).nonzero()[0].tolist() == [1]
        assert fpm.to_numpy_fp(_bits(8, [1]), fp_info=None).nonzero()[0].tolist() == [1]
        with pytest.raises(UnsupportedOptionError, match="fp_info"):
            fpm.to_numpy_fp(_bits(8, [1]), object())

    def test_iterable(self):
        out = fpm.iterable_to_numpy_fps([_bits(8, [1]), None])
        assert out[0].tolist() == [False, True] + [False] * 6
        assert out[1] is None


class TestHexStrings:
    def test_round_trip(self):
        fp = _bits(128, [0, 7, 127])
        assert fpm.from_hex_string(fpm.to_hex_string(fp)) == fp


class TestMetrics:
    a = _bits(64, [1, 5, 9, 20])
    b = _bits(64, [1, 5, 30])

    def test_tanimoto(self):
        func, is_similarity = fpm.get_comparison_metric("Tanimoto")
        assert func(self.a, self.b) == pytest.approx(0.4)
        assert is_similarity is True

    def test_euclidean_matches_openeye_formula(self):
        assert fpm.euclidean_similarity(self.a, self.b) == pytest.approx(math.sqrt((2 + 59) / 64))

    def test_manhattan_matches_openeye_formula(self):
        assert fpm.manhattan_distance(self.a, self.b) == pytest.approx(3 / 64)

    def test_jaccard_is_one_minus_tanimoto(self):
        assert fpm.jaccard_distance(self.a, self.b) == pytest.approx(0.6)

    def test_classification(self):
        flags = {name: flag for name, (_, flag) in fpm.comparison_metric.items()}
        assert flags == {"tanimoto": True, "euclidean": True, "dice": True, "cosine": True,
                         "manhattan": False, "jaccard": False}

    def test_unknown_metric(self):
        with pytest.raises(KeyError):
            fpm.get_comparison_metric("hamming")

    @pytest.mark.parametrize("name", sorted(fpm.comparison_metric))
    def test_mixed_widths_raise(self, name):
        """RDKit folds the longer vector and returns a number; every metric rejects mixed sizes instead."""
        func, _ = fpm.get_comparison_metric(name)
        with pytest.raises(ValueError, match="64 vs 128"):
            func(self.a, _bits(128, [1, 5, 30]))

    def test_fpdist_compressed(self):
        fps = [self.a, self.b, self.a]
        out = fpm.fpdist(fps, "tanimoto")
        assert isinstance(out, np.ndarray)
        assert out.tolist() == pytest.approx([0.4, 1.0, 0.4])

    def test_fpdist_callable(self):
        out = fpm.fpdist([self.a, self.b], lambda x, y: 7.0)
        assert out.tolist() == [7.0]

    def test_fpdist_mixed_widths_raise_for_callable(self):
        with pytest.raises(ValueError, match="64 vs 128"):
            fpm.fpdist([self.a, _bits(128, [1])], lambda x, y: 7.0)
