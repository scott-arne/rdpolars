import rdpolars


class TestVersion:
    def test_version_is_initial_release(self):
        """rdpolars is released as 1.0.0 (spec I4)."""
        assert rdpolars.__version__ == "1.0.0"
