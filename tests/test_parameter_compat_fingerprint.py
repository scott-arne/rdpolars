"""F4 parameter-compatibility rows for fingerprints (spec F4, G4)."""

import pytest
from rdkit import Chem

from rdpolars import fingerprint as fpm
from rdpolars.exceptions import UnsupportedOptionError
from tests._util import make_mol


class TestF4OpenEyeOnlyFunctionsFingerprint:
    """get_openeye_fp_info, get_atom_mask and get_bond_mask have no counterpart (G3)."""

    @pytest.mark.parametrize("name", ["get_openeye_fp_info", "get_atom_mask", "get_bond_mask", "OEJaccard"])
    def test_absent(self, name):
        assert not hasattr(fpm, name)


class TestF4FingerprintParameters:
    """fptype, num_bits, min_distance, max_distance follow cnotebook D3."""

    @pytest.mark.parametrize("fptype", ["tree", "lingo", "Tree"])
    def test_openeye_only_types_raise(self, fptype):
        with pytest.raises(UnsupportedOptionError, match="fptype"):
            fpm.fingerprint_maker(fptype, 4096, 0, 4)

    def test_none_is_path(self):
        mol = make_mol("CCO")
        assert fpm.fingerprint_maker(None, 1024, 0, 4)(mol) == fpm.fingerprint_maker("path", 1024, 0, 4)(mol)

    def test_maccs_ignores_size_and_distances(self):
        mol = make_mol("c1ccccc1O")
        assert fpm.fingerprint_maker("maccs", 64, 2, 9)(mol) == fpm.fingerprint_maker("maccs", 4096, 0, 4)(mol)

    def test_circular_min_distance_raises(self):
        with pytest.raises(UnsupportedOptionError, match="min_distance"):
            fpm.fingerprint_maker("circular", 2048, 1, 3)

    def test_fingerprint_options_reach_the_generator(self):
        """RDKit generator arguments travel in fingerprint_options (F4 rule 4)."""
        plain = fpm.fingerprint_maker("path", 1024, 0, 4, fingerprint_options={"useBondOrder": False})
        assert plain(make_mol("C=CC")) == plain(make_mol("CCC"))
        ordered = fpm.fingerprint_maker("path", 1024, 0, 4)
        assert ordered(make_mol("C=CC")) != ordered(make_mol("CCC"))


class TestF4AtomBondType:
    """atom_type and bond_type default to None; OpenEye names and masks raise."""

    @pytest.mark.parametrize("value", ["DefaultPathAtom", "AtomicNumber|Aromaticity", 0x1F])
    def test_atom_type_raises(self, value):
        with pytest.raises(UnsupportedOptionError, match="atom_type"):
            fpm.fingerprint_maker("path", 1024, 0, 4, value)

    @pytest.mark.parametrize("value", ["DefaultPathBond", 3])
    def test_bond_type_raises(self, value):
        with pytest.raises(UnsupportedOptionError, match="bond_type"):
            fpm.fingerprint_maker("path", 1024, 0, 4, None, value)

    def test_none_is_accepted(self):
        assert fpm.fingerprint_maker("path", 1024, 0, 4, None, None)(make_mol("CCO")).GetNumBits() == 1024


class TestF4Desalt:
    """desalt works on a copy; stored molecules never change; None rows give None."""

    def test_input_molecule_is_not_modified(self):
        salt = make_mol("CCO.[Na+].[Cl-]", "salt")
        before = Chem.MolToSmiles(salt)
        list(fpm.make_fingerprints([salt], "path", 512, 0, 4, desalt=True))
        assert Chem.MolToSmiles(salt) == before
        assert salt.GetNumAtoms() == 5

    def test_none_rows(self):
        assert list(fpm.make_fingerprints([None], "path", 512, 0, 4, desalt=True)) == [None]


class TestF4Metric:
    """Metric names and their similarity/distance classification match oepolars."""

    @pytest.mark.parametrize("name", ["tanimoto", "dice", "cosine", "euclidean", "manhattan", "jaccard"])
    def test_supported(self, name):
        func, _ = fpm.get_comparison_metric(name)
        a = fpm.fingerprint_maker("path", 256, 0, 4)(make_mol("CCO"))
        assert isinstance(func(a, a), float)
