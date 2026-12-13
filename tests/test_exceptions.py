import pytest

from rdpolars import exceptions as exc


class TestExceptionHierarchy:
    @pytest.mark.parametrize(
        "cls",
        [exc.FileError, exc.UnsupportedFileFormat, exc.InvalidSMARTS, exc.InvalidMolecule, exc.LazyOperationError],
    )
    def test_subclasses_base(self, cls):
        assert issubclass(cls, exc.RDPolarsError)

    def test_unsupported_option_is_value_error(self):
        """F4 rule 2: UnsupportedOptionError(ValueError) lives in rdpolars.exceptions."""
        assert issubclass(exc.UnsupportedOptionError, ValueError)
        assert issubclass(exc.UnsupportedOptionError, exc.RDPolarsError)

    def test_unsupported_option_message_names_parameter_and_alternative(self):
        err = exc.UnsupportedOptionError("flavor", 3, instead="reader_options")
        assert "flavor" in str(err)
        assert "3" in str(err)
        assert "reader_options" in str(err)
        assert err.parameter == "flavor" and err.value == 3 and err.instead == "reader_options"

    def test_unsupported_option_without_alternative(self):
        err = exc.UnsupportedOptionError("adjustH", True, reason="RDKit matching has no hydrogen adjustment")
        assert "adjustH" in str(err)
        assert "RDKit matching has no hydrogen adjustment" in str(err)
        assert err.instead is None
