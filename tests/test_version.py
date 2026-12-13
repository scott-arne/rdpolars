import rdpolars


class TestVersion:
    def test_version_is_initial_release(self):
        """rdpolars starts at 0.1.0 and stays there until the 1.0.0 release step (spec I4)."""
        assert rdpolars.__version__ == "0.1.0"
