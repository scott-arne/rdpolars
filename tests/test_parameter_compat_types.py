"""F4 parameter-compatibility rows for formats, molecule types and query formats (spec F4, G4).

Class names start with ``TestF4<Row>``; Task 47 checks that every applicable row has a class.
"""

import pytest
from rdkit import Chem

from rdpolars import util
from rdpolars.exceptions import UnsupportedFileFormat, UnsupportedOptionError
from rdpolars.types import MoleculeTypeKind
from rdpolars.types.molecule import _normalize_molecule_type
from rdpolars.types.query import _normalize_query_format


class TestF4MoleculeFormat:
    """Format names map to RDKit formats; OpenEye-only names and integer constants raise."""

    @pytest.mark.parametrize("name", ["oeb", "oez", "oedb", "oedu", "OEB"])
    def test_openeye_formats_raise(self, name):
        with pytest.raises(UnsupportedOptionError, match="molecule_format"):
            util.get_format(name)

    @pytest.mark.parametrize("value", [1, 3, True])
    def test_integer_constants_raise(self, value):
        with pytest.raises(UnsupportedOptionError, match="molecule_format"):
            util.get_format(value)

    def test_oeb_suggests_rdkit_format(self):
        with pytest.raises(UnsupportedOptionError, match="'rdkit'"):
            util.get_format("oeb")

    def test_mol2_reads_but_does_not_write(self):
        with pytest.raises(UnsupportedFileFormat):
            util.molecule_to_string(Chem.MolFromSmiles("CCO"), "mol2")


class TestF4MoleculeType:
    """MoleculeTypeKind is DEFAULT, "mol" or "rwmol"; OpenEye names raise."""

    @pytest.mark.parametrize("name", ["oemol", "oegraphmol", "oeqmol", "OEGraphMol"])
    def test_openeye_names_raise(self, name):
        with pytest.raises(UnsupportedOptionError, match="molecule_type"):
            _normalize_molecule_type(name)

    def test_openeye_class_raises(self):
        fake_cls = type("OEGraphMol", (), {"__module__": "oechem"})
        with pytest.raises(UnsupportedOptionError, match="molecule_type"):
            _normalize_molecule_type(fake_cls)

    def test_unknown_name_is_plain_value_error(self):
        with pytest.raises(ValueError) as info:
            _normalize_molecule_type("bogus")
        assert not isinstance(info.value, UnsupportedOptionError)

    def test_rdkit_names(self):
        assert _normalize_molecule_type("rwmol") is MoleculeTypeKind.RWMOL


class TestF4QueryFormat:
    """SMARTS is supported; SMIRKS raises because RDKit parses it as a reaction."""

    def test_smarts(self):
        assert _normalize_query_format("SMARTS").value == "smarts"

    def test_smirks_raises(self):
        with pytest.raises(UnsupportedOptionError, match="reaction"):
            _normalize_query_format("smirks")
