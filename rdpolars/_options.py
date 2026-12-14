"""Helpers for F4 parameter compatibility: neutral-value checks and RDKit option dicts."""

from collections.abc import Mapping
from typing import Any

from rdpolars.exceptions import UnsupportedOptionError


def require_none(parameter: str, value: object, instead: str | None = None) -> None:
    """Reject any value but ``None`` for a parameter without an RDKit equivalent.

    :param parameter: Parameter name, used in the error message.
    :param value: Value passed by the caller.
    :param instead: RDKit option to suggest.
    :raises UnsupportedOptionError: If *value* is not ``None``.
    """
    if value is not None:
        raise UnsupportedOptionError(parameter, value, instead=instead)


def require_false(parameter: str, value: bool, instead: str | None = None) -> None:
    """Reject ``True`` for a flag without an RDKit equivalent.

    :raises UnsupportedOptionError: If *value* is truthy.
    """
    if value:
        raise UnsupportedOptionError(parameter, value, instead=instead)


def apply_options(target: object, options: Mapping[str, Any] | None, *, parameter: str) -> None:
    """Set RDKit parameter-object attributes from a caller's option dict.

    RDKit parameter objects raise ``AttributeError`` for unknown names; that is reported as a
    ``TypeError`` naming the rdpolars parameter, the way Python reports an unknown keyword.

    :param target: RDKit parameter object (for example ``Chem.SmilesParserParams``).
    :param options: Attribute values, or ``None``.
    :param parameter: Name of the rdpolars parameter that carried *options*.
    :raises TypeError: If a key is not an attribute of *target*.
    """
    for key, value in (options or {}).items():
        # Some RDKit releases (2024.09) accept new attributes on parameter objects instead of
        # raising, so an unknown name is caught here rather than left to setattr.
        if not hasattr(target, key):
            raise TypeError(f"{parameter} has no option {key!r} for {type(target).__name__}")
        try:
            setattr(target, key, value)
        except AttributeError as err:
            raise TypeError(f"{parameter} has no option {key!r} for {type(target).__name__}") from err


def is_openeye_object(value: object) -> bool:
    """Return whether *value* (an instance or a class) comes from the OpenEye Toolkits.

    Checks the defining module name so that rdpolars never imports OpenEye. OpenEye's SWIG classes
    report bare module names (``oechem``, ``oegraphsim``, ...), so a dotless ``oe*`` module counts,
    as does ``openeye.*``.
    """
    cls = value if isinstance(value, type) else type(value)
    module = cls.__module__
    return module.split(".", 1)[0] == "openeye" or (module.startswith("oe") and "." not in module
                                                     and module not in ("oepandas", "oepolars"))
