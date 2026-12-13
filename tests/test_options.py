import pytest
from rdkit import Chem

from rdpolars._options import apply_options, is_openeye_object, require_false, require_none
from rdpolars.exceptions import UnsupportedOptionError


class TestRequireNone:
    def test_none_passes(self):
        require_none("flavor", None)

    @pytest.mark.parametrize("value", [0, 1, "default"])
    def test_other_values_raise(self, value):
        with pytest.raises(UnsupportedOptionError, match="flavor"):
            require_none("flavor", value, instead="reader_options")


class TestRequireFalse:
    def test_false_passes(self):
        require_false("adjustH", False)

    def test_true_raises(self):
        with pytest.raises(UnsupportedOptionError, match="adjustH"):
            require_false("adjustH", True)


class TestApplyOptions:
    def test_sets_known_attributes(self):
        params = Chem.SmilesParserParams()
        apply_options(params, {"sanitize": False, "allowCXSMILES": True}, parameter="reader_options")
        assert params.sanitize is False
        assert params.allowCXSMILES is True

    def test_unknown_key_raises_type_error_naming_parameter(self):
        params = Chem.SmilesParserParams()
        with pytest.raises(TypeError, match="reader_options"):
            apply_options(params, {"bogus": 1}, parameter="reader_options")

    def test_none_is_no_op(self):
        params = Chem.SmilesParserParams()
        apply_options(params, None, parameter="reader_options")
        assert params.sanitize is True


class TestIsOpenEyeObject:
    def test_rdkit_object_is_not_openeye(self):
        assert not is_openeye_object(Chem.MolFromSmiles("CCO"))

    def test_detects_by_module_without_importing_openeye(self):
        fake_cls = type("OEMol", (), {"__module__": "oechem"})
        assert is_openeye_object(fake_cls())
        assert is_openeye_object(fake_cls)
