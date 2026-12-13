"""DisplayType extension type and the MolDisplay protocol for RDKit depictions."""

from typing import Protocol, runtime_checkable

import polars as pl
from rdkit import Chem


@runtime_checkable
class MolDisplay(Protocol):
    """Anything that holds a depiction of one RDKit molecule (cnotebook's ``RDKitDisplay`` qualifies).

    rdpolars defines the protocol itself so it depends neither on cnotebook nor on rdpandas (spec G2).
    """

    @property
    def mol(self) -> Chem.Mol: ...

    @property
    def width(self) -> float: ...

    @property
    def height(self) -> float: ...

    def copy(self) -> "MolDisplay": ...


class DisplayType(pl.BaseExtension):
    """Polars extension type for ``MolDisplay`` objects (registered as ``rddisplay``).

    :param token: Opaque per-column token stored in the dtype metadata.
    """

    def __init__(self, token: str | None = None) -> None:
        super().__init__("rddisplay", pl.Object, token)

    @property
    def token(self) -> str | None:
        """The per-column token, or ``None``."""
        return self.ext_metadata()


def _copy_display(disp: object) -> MolDisplay | None:
    """Copy a display through its ``copy()`` method.

    :raises TypeError: If *disp* is neither ``None`` nor a ``MolDisplay``.
    """
    if disp is None:
        return None
    if not isinstance(disp, MolDisplay):
        raise TypeError(f"Display values must satisfy the MolDisplay protocol, got {type(disp).__name__}")
    return disp.copy()


pl.register_extension_type("rddisplay", DisplayType)
