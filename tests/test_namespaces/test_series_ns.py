import math

import numpy as np
import polars as pl
import pytest
from rdkit import Chem, DataStructs

import rdpolars as rdpl
from rdpolars import namespaces
from rdpolars.exceptions import InvalidSMARTS, UnsupportedOptionError
from tests._util import FakeDisplay, make_mol


def _mols(*smiles):
    return pl.Series("mol", [None if s is None else make_mol(s) for s in smiles], dtype=rdpl.MoleculeType())


class TestProviderRegistration:
    def test_chem_namespace_exists(self):
        assert hasattr(pl.Series("x", [1]), "chem")

    def test_provider_owns_rdpolars_dtypes_only(self):
        assert namespaces.owns_dtype(rdpl.MoleculeType())
        assert namespaces.owns_dtype(rdpl.FingerprintType("t"))
        assert not namespaces.owns_dtype(pl.String)
        assert namespaces.PROVIDER.name == "rdpolars" and namespaces.PROVIDER.toolkit == "rdkit"


class TestAsMolecule:
    def test_from_smiles_strings(self):
        out = pl.Series("smi", ["CCO", None, "bad smiles"]).chem.as_molecule()
        assert out.dtype.ext_name() == "rdmolecule"
        values = out.to_list()
        assert values[0].GetNumAtoms() == 3 and values[1] is None and values[2] is None

    def test_existing_molecule_series_returned_as_is(self):
        s = _mols("CCO")
        assert s.chem.as_molecule() is s

    def test_keeps_token_when_copying(self):
        s = pl.Series("mol", [make_mol("CCO", "x")], dtype=rdpl.MoleculeType("tok"))
        out = s.chem.as_molecule(no_title=True)
        assert out.dtype.token == "tok"
        assert not out[0].HasProp("_Name") and s[0].HasProp("_Name")

    def test_sdf_blocks(self):
        block = Chem.MolToMolBlock(make_mol("CCO", "ethanol"))
        assert pl.Series("b", [block]).chem.as_molecule("sdf")[0].GetProp("_Name") == "ethanol"

    def test_molecule_type(self):
        out = pl.Series("smi", ["CCO"]).chem.as_molecule(molecule_type="rwmol")
        assert type(out[0]) is Chem.RWMol


class TestAsMoleculeTypeValidation:
    @staticmethod
    def _series(kind):
        if kind == "molecule":
            return _mols("CCO")
        if kind == "object":
            return pl.Series("m", [make_mol("CCO")], dtype=pl.Object)
        if kind == "null":
            return pl.Series("n", [None, None], dtype=pl.String)
        if kind == "null_molecule":
            return _mols(None, None)
        return pl.Series("e", [], dtype=pl.String)

    @pytest.mark.parametrize("kind", ["molecule", "object", "null", "null_molecule", "empty"])
    @pytest.mark.parametrize(
        ("molecule_type", "error"),
        [
            ("oemol", UnsupportedOptionError),
            ("bogus", ValueError),
            (7, ValueError),
        ],
    )
    def test_invalid_molecule_type_raises_for_every_series(self, kind, molecule_type, error):
        with pytest.raises(error):
            self._series(kind).chem.as_molecule(molecule_type=molecule_type)


class TestAsQuery:
    def test_from_smarts(self):
        out = pl.Series("q", ["[#6]-[#8]", None]).chem.as_query()
        assert out.dtype.ext_name() == "rdquery"
        assert make_mol("CCO").HasSubstructMatch(out[0])
        assert out.to_list()[1] is None


class TestAsQueryFormatValidation:
    @staticmethod
    def _series(kind):
        if kind == "query":
            return pl.Series("q", [Chem.MolFromSmarts("[#6]")], dtype=rdpl.QueryType())
        if kind == "mol":
            return pl.Series("m", [make_mol("CCO")], dtype=pl.Object)
        if kind == "null":
            return pl.Series("n", [None, None], dtype=pl.String)
        return pl.Series("e", [], dtype=pl.String)

    @pytest.mark.parametrize("kind", ["query", "mol", "null", "empty"])
    @pytest.mark.parametrize(
        ("query_format", "error"),
        [
            ("smirks", UnsupportedOptionError),
            ("bogus", ValueError),
            (7, ValueError),
        ],
    )
    def test_invalid_format_raises_for_every_series(self, kind, query_format, error):
        with pytest.raises(error):
            self._series(kind).chem.as_query(query_format)


class TestIsValid:
    def test_nulls_and_empty_molecules_are_invalid(self):
        s = pl.Series("mol", [make_mol("CCO"), None, Chem.Mol()], dtype=rdpl.MoleculeType())
        assert s.chem.is_valid().to_list() == [True, False, False]

    def test_wrong_dtype(self):
        with pytest.raises(TypeError, match="is_valid"):
            pl.Series("x", [1]).chem.is_valid()


class TestToSmiles:
    def test_canonical_isomeric_default(self):
        assert _mols("OCC", None, "C[C@H](N)O").chem.to_smiles().to_list() == ["CCO", None, "C[C@H](N)O"]

    def test_wrong_dtype(self):
        with pytest.raises(TypeError, match="to_smiles"):
            pl.Series("x", ["CCO"]).chem.to_smiles()


class TestSubstructureSearch:
    def test_smarts(self):
        assert _mols("c1ccccc1", "CCO").chem.substructure_search("c1ccccc1").to_list() == [True, False]

    def test_mol_pattern(self):
        assert _mols("c1ccccc1O", "CCO").chem.substructure_search(Chem.MolFromSmarts("c[OH]")).to_list() == [True, False]

    def test_filter_is_inverse(self):
        assert _mols("c1ccccc1", "CCO").chem.substructure_filter("c1ccccc1").to_list() == [False, True]

    def test_filter_keeps_missing_and_empty_rows(self):
        """substructure_filter is the exact inverse of search, so None and empty rows are True (spec 14, Task 38)."""
        s = pl.Series("mol", [make_mol("c1ccccc1"), None, Chem.Mol()], dtype=rdpl.MoleculeType())
        assert s.chem.substructure_search("c1ccccc1").to_list() == [True, False, False]
        assert s.chem.substructure_filter("c1ccccc1").to_list() == [False, True, True]

    def test_invalid_smarts(self):
        with pytest.raises(InvalidSMARTS):
            _mols("CCO").chem.substructure_search("[C;")


class TestCopies:
    def test_copy_molecules_independent(self):
        s = _mols("CCO")
        copied = s.chem.copy_molecules()
        assert copied[0] is not s[0]
        assert Chem.MolToSmiles(copied[0]) == "CCO"

    def test_deepcopy_displays(self):
        s = pl.Series("d", [FakeDisplay(make_mol("CCO"))], dtype=rdpl.DisplayType("t"))
        copied = s.chem.deepcopy()
        assert copied[0] is not s[0] and copied.dtype.token == "t"

    def test_deepcopy_rejects_other_dtypes(self):
        with pytest.raises(TypeError, match="deepcopy"):
            pl.Series("x", [1]).chem.deepcopy()


class TestFingerprints:
    def test_create_fingerprints_and_metadata(self):
        fps = _mols("CCO", None).chem.create_fingerprints("circular", 1024, 0, 2)
        assert fps.dtype.ext_name() == "rdfingerprint"
        assert fps[0].GetNumBits() == 1024 and fps.to_list()[1] is None
        assert fps.chem.metadata["fptype"] == "circular"
        assert fps.chem.metadata["num_bits"] == 1024

    def test_numpy_fingerprints(self):
        out = _mols("CCO").chem.create_numpy_fingerprints("path", 128, 0, 4)
        assert out.dtype == pl.Object and out[0].shape == (128,)

    def test_fp_helpers(self):
        fps = _mols("CCO", None, "c1ccccc1").chem.create_fingerprints("path", 256, 0, 4)
        assert fps.chem.fp_num_bits() == 256
        hexes = fps.chem.to_hex_strings().to_list()
        assert hexes[1] == "" and DataStructs.CreateFromFPSText(hexes[0]) == fps[0]
        arr = fps.chem.fp_to_numpy()
        assert arr.shape == (3, 256) and not arr[1].any()

    def test_copy_fingerprints_keeps_metadata(self):
        fps = _mols("CCO").chem.create_fingerprints("path", 256, 0, 4)
        copied = fps.chem.copy_fingerprints()
        assert copied[0] is not fps[0] and copied[0] == fps[0]
        assert copied.chem.metadata["num_bits"] == 256

    def test_tanimoto_and_jaccard(self):
        fps = _mols("CCO", None, "CCO").chem.create_fingerprints("path", 256, 0, 4)
        sims = fps.chem.tanimoto(fps[0]).to_list()
        assert sims[0] == pytest.approx(1.0) and math.isnan(sims[1])
        assert fps.chem.jaccard(fps).to_list()[2] == pytest.approx(0.0)

    def test_tanimoto_length_mismatch(self):
        fps = _mols("CCO", "CC").chem.create_fingerprints("path", 256, 0, 4)
        with pytest.raises(ValueError, match="different lengths"):
            fps.chem.tanimoto(fps.head(1))

    def test_tanimoto_rejects_mixed_widths(self):
        """RDKit folds the longer fingerprint and returns a number; rdpolars raises instead (Task 43)."""
        fps = _mols("CCO").chem.create_fingerprints("path", 256, 0, 4)
        wide = _mols("CCO").chem.create_fingerprints("path", 512, 0, 4)
        with pytest.raises(ValueError, match="sizes differ"):
            fps.chem.tanimoto(wide[0])
        with pytest.raises(ValueError, match="sizes differ"):
            fps.chem.tanimoto(wide)

    def test_pdist_skips_missing(self):
        fps = _mols("CCO", None, "CCO").chem.create_fingerprints("path", 256, 0, 4)
        out = fps.chem.pdist()
        assert isinstance(out, np.ndarray) and out.tolist() == pytest.approx([1.0])
