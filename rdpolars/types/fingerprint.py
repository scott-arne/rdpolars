"""FingerprintType extension type for RDKit bit-vector fingerprints."""

import polars as pl


class FingerprintType(pl.BaseExtension):
    """Polars extension type for ``ExplicitBitVect`` fingerprints (registered as ``rdfingerprint``).

    :param token: Opaque per-column token stored in the dtype metadata.
    """

    def __init__(self, token: str | None = None) -> None:
        super().__init__("rdfingerprint", pl.Object, token)

    @property
    def token(self) -> str | None:
        """The per-column token, or ``None``."""
        return self.ext_metadata()


pl.register_extension_type("rdfingerprint", FingerprintType)
