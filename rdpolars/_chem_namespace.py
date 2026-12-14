"""Shared ``.chem`` accessor registry for chemistry DataFrame packages (protocol v1).

This file is identical byte for byte in oepandas, oepolars, rdpandas and rdpolars.
The canonical copy is ``oepandas/_chem_namespace.py``. To change it, edit the
canonical copy, copy it into the other three packages, and update
``EXPECTED_SHA256`` in every copy of ``tests/test_chem_namespace_conformance.py``.

The first package to register a provider for a DataFrame library installs a
dispatching ``.chem`` accessor on that library's Series and DataFrame (and
LazyFrame for polars). The dispatcher class carries ``__chem_protocol__`` and a
plain-dict state that every copy of this module reads and writes, so a later
registration from another package adds to the same table, and every call runs
in the copy that installed the accessor. Neither pandas nor polars is imported
until a function needs it.

Releases of oepandas before 3.4.0 and of oepolars before 0.6.0 register a plain
``.chem`` accessor when imported. Installing the dispatcher raises ``ImportError``
while such a release is installed, whether or not it has been imported yet, so
the outcome does not depend on import order.

Each call goes to one provider. A Series goes to the provider that owns its
dtype. A DataFrame or LazyFrame call goes to the provider that owns the columns
it names through a parameter in ``COLUMN_PARAMETERS``; methods in
``SCAN_ALL_METHODS``, writers (``to_*``, ``write_*``), and methods in
``SCAN_ALL_BY_DEFAULT_METHODS`` called without columns consider every column of
the frame instead. Owned columns of two toolkits raise ``MixedToolkitError``, as
does a ``toolkit=`` keyword that disagrees with the owned columns. When no owned
column is involved, an explicit ``toolkit=`` chooses; otherwise a method that
exactly one provider defines goes to that provider (so methods attached to one
provider's namespace class with ``setattr`` keep working beside other
providers); otherwise the preference from ``set_default_toolkit`` chooses, and
then the first registered provider.

A provider's own code must call its namespace classes directly (for example
``SeriesNamespace(series).method()``), never through ``.chem``: a call through
``.chem`` on a column the provider does not own may be routed to another
toolkit's provider. A provider method reached through ``.chem`` runs one frame
below the caller (inside this module's wrapper), so a warning it emits with a
fixed ``stacklevel`` points into this module; methods registered with
``register_series_method`` and its siblings run directly.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import sys
import threading
import types
import warnings
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

CHEM_PROTOCOL = 1

_ACCESSOR = "chem"
_KINDS: dict[str, tuple[str, ...]] = {
    "pandas": ("series", "dataframe"),
    "polars": ("series", "dataframe", "lazyframe"),
}
_OBJECT_ATTRS = {"series": "_series", "dataframe": "_df", "lazyframe": "_lf"}
_UPGRADE_HINTS = {"pandas": "oepandas>=3.4.0", "polars": "oepolars>=0.6.0"}
#: The package whose releases before protocol v1 register a plain ``.chem`` accessor on import.
_LEGACY_PACKAGES = {"pandas": "oepandas", "polars": "oepolars"}
_MISSING: Any = object()

#: Provider method parameters whose values name DataFrame columns. Providers keep these names.
COLUMN_PARAMETERS = frozenset(
    {"column", "columns", "molecule_column", "molecule_columns", "primary_molecule_column"}
)

#: DataFrame and LazyFrame methods that act on every owned column of the frame. Writers (methods
#: named ``to_*`` or ``write_*``) are routed the same way, because they write every column.
SCAN_ALL_METHODS = frozenset({"detect_molecule_columns", "has_molecule_columns", "molecule_columns"})
#: DataFrame and LazyFrame methods that act on the columns they name, or on every owned column when
#: they name none.
SCAN_ALL_BY_DEFAULT_METHODS = frozenset({"filter_valid"})
_SCAN_ALL_PREFIXES = ("to_", "write_")


class ChemNamespaceError(Exception):
    """Raised when a ``.chem`` call cannot be routed to a provider."""


class MixedToolkitError(ChemNamespaceError, TypeError):
    """Raised when one ``.chem`` call involves columns owned by different toolkits."""


@dataclass(frozen=True)
class ChemProvider:
    """A package that serves ``.chem`` for the columns it owns.

    :param name: Package name, for example ``"oepandas"``.
    :param toolkit: Toolkit name, ``"openeye"`` or ``"rdkit"``.
    :param owns_dtype: Returns true for the dtypes this package owns.
    :param series_namespace: Class instantiated with the Series.
    :param dataframe_namespace: Class instantiated with the DataFrame.
    :param lazyframe_namespace: Class instantiated with the LazyFrame (required for polars).
    """

    name: str
    toolkit: str
    owns_dtype: Callable[[Any], bool]
    series_namespace: type
    dataframe_namespace: type
    lazyframe_namespace: type | None = None


def _check_library(library: str) -> None:
    if library not in _KINDS:
        raise ValueError(f"library must be 'pandas' or 'polars', not {library!r}")


def _hosts(library: str) -> dict[str, type]:
    _check_library(library)
    if library == "pandas":
        import pandas as pd

        return {"series": pd.Series, "dataframe": pd.DataFrame}
    import polars as pl

    return {"series": pl.Series, "dataframe": pl.DataFrame, "lazyframe": pl.LazyFrame}


def _register_accessor(library: str, kind: str, cls: type, accessor: str) -> None:
    """Install *cls* as ``<host>.<accessor>`` through the library's registration API."""
    with warnings.catch_warnings():
        # Both libraries warn when a name is registered again, which happens on module reloads.
        warnings.simplefilter("ignore", UserWarning)
        register: Callable[[str], Callable[[type], type]]
        if library == "pandas":
            from pandas.api.extensions import register_dataframe_accessor, register_series_accessor

            register = register_series_accessor if kind == "series" else register_dataframe_accessor
        else:
            import polars as pl

            register = {
                "series": pl.api.register_series_namespace,
                "dataframe": pl.api.register_dataframe_namespace,
                "lazyframe": pl.api.register_lazyframe_namespace,
            }[kind]
        register(accessor)(cls)


def _installed(library: str, accessor: str) -> dict[str, type]:
    """Return the protocol accessors installed under *accessor*, by kind.

    :raises ImportError: If a class without ``__chem_protocol__`` holds the name.
    """
    found: dict[str, type] = {}
    for kind, host in _hosts(library).items():
        cls = getattr(host, accessor, None)
        if cls is None:
            continue
        protocol = getattr(cls, "__chem_protocol__", None)
        if not isinstance(protocol, int) or protocol < CHEM_PROTOCOL:
            owner = f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__qualname__', cls)}"
            raise ImportError(
                f"{host.__name__}.{accessor} is registered by {owner}, which does not implement the .chem "
                f"provider protocol v1. Upgrade to {_UPGRADE_HINTS[library]} or later."
            )
        found[kind] = cls
    return found


def _check_legacy_package(library: str) -> None:
    """Refuse to install the dispatcher while a pre-v1 release of the library's OpenEye package is installed.

    Such a release registers a plain ``.chem`` accessor on import, replacing a dispatcher installed
    before it. :func:`_installed` catches the release when it was imported first; this check catches
    it before it is imported, so the outcome does not depend on import order. A release is pre-v1 when
    its package directory has no ``_chem_namespace.py``. Only the top-level name is looked up, which
    does not import the package. A namespace package is not a release: a plain directory of that name
    on ``sys.path``, such as a source checkout's parent directory, is ignored.

    :raises ImportError: If a pre-v1 release is installed or imported.
    """
    name = _LEGACY_PACKAGES[library]
    module = sys.modules.get(name)
    if module is not None:
        # A namespace package has no __file__.
        found = getattr(module, "__path__", None) if getattr(module, "__file__", None) is not None else None
    else:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            return
        # A namespace package has no origin.
        found = None if spec is None or spec.origin is None else spec.submodule_search_locations
    locations = [path for path in found or () if os.path.isfile(os.path.join(path, "__init__.py"))]
    if not locations or any(os.path.isfile(os.path.join(path, "_chem_namespace.py")) for path in locations):
        return
    raise ImportError(
        f"{name} in {', '.join(locations)} does not implement the .chem provider protocol v1 and would replace "
        f"the .chem accessor when imported. Upgrade to {_UPGRADE_HINTS[library]} or later."
    )


def _state(library: str, accessor: str, *, create: bool) -> dict[str, Any] | None:
    """Return the shared state behind *accessor*, installing the dispatcher when *create* is true."""
    installed = _installed(library, accessor)
    if installed:
        state: dict[str, Any] = next(iter(installed.values())).__chem_state__
    elif not create:
        return None
    else:
        if accessor == _ACCESSOR:
            # Pre-v1 packages only ever take the real name, so other accessor names need no check.
            _check_legacy_package(library)
        state = {
            "protocol": CHEM_PROTOCOL,
            "library": library,
            "providers": [],
            "methods": {kind: {} for kind in _KINDS[library]},
            "preference": None,
            "errors": (ChemNamespaceError, MixedToolkitError),
        }
    if create:
        for kind in _KINDS[library]:
            if kind not in installed:
                _register_accessor(library, kind, _dispatcher_class(library, kind, state), accessor)
    return state


def _dispatcher_class(library: str, kind: str, state: dict[str, Any]) -> type:
    error, mixed = state["errors"]
    return type(
        f"Chem{kind.capitalize()}Dispatcher",
        (_ChemDispatcher,),
        {
            "__module__": __name__,
            "__chem_state__": state,
            "__chem_library__": library,
            "__chem_kind__": kind,
            "ChemNamespaceError": error,
            "MixedToolkitError": mixed,
        },
    )


class _ChemDispatcher:
    """Base class of the installed ``.chem`` accessors; routes each call to one provider."""

    __chem_protocol__ = CHEM_PROTOCOL
    __chem_state__: dict[str, Any]
    __chem_library__: str
    __chem_kind__: str
    ChemNamespaceError: type[Exception] = ChemNamespaceError
    MixedToolkitError: type[Exception] = MixedToolkitError

    def __init__(self, obj: Any) -> None:
        self._obj = obj
        setattr(self, _OBJECT_ATTRS[self.__chem_kind__], obj)
        # Keyed by namespace class, not provider name, so a provider replaced under the same
        # name is picked up by accessor instances created before the replacement.
        self._namespaces: dict[type, Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return _lookup(self, name)

    def __dir__(self) -> list[str]:
        names = set(super().__dir__())
        state = self.__chem_state__
        names.update(state["methods"][self.__chem_kind__])
        for provider in state["providers"]:
            cls = _namespace_class(provider, self.__chem_kind__)
            names.update(n for n in dir(cls) if not n.startswith("_"))
        return sorted(names)

    def provider_for(self, *columns: Hashable, toolkit: str | None = None) -> ChemProvider:
        """Return the provider that would handle a call on this object.

        No method is named, so when no owned column is involved the answer comes from toolkit
        resolution; a call to a method that only one provider defines goes to that provider instead.

        :param columns: Column names a DataFrame call would name; none means every column.
            Ignored for a Series.
        :param toolkit: The ``toolkit=`` value the call would pass.
        :returns: The chosen provider record.
        :raises MixedToolkitError: If the columns span toolkits or disagree with *toolkit*.
        :raises ChemNamespaceError: If no provider can serve the call.
        """
        return _choose(self, list(columns) if columns else None, toolkit)

    def _namespace(self, provider: Any) -> Any:
        cls = _namespace_class(provider, self.__chem_kind__)
        namespace = self._namespaces.get(cls)
        if namespace is None:
            namespace = cls(self._obj)
            self._namespaces[cls] = namespace
        return namespace


def _namespace_class(provider: Any, kind: str) -> type:
    cls: type = getattr(provider, f"{kind}_namespace")
    return cls


def _is_method(static: Any) -> bool:
    return inspect.isfunction(static) or isinstance(static, (staticmethod, classmethod))


def _lookup(disp: _ChemDispatcher, name: str) -> Any:
    state = disp.__chem_state__
    kind = disp.__chem_kind__
    entry = state["methods"][kind].get(name)
    if entry is not None and entry[1]:
        return _bind(entry[0], disp)
    defined = [
        static
        for provider in state["providers"]
        if (static := inspect.getattr_static(_namespace_class(provider, kind), name, _MISSING)) is not _MISSING
    ]
    if defined:
        if all(_is_method(static) for static in defined):
            return _bound_call(disp, name, defined[0])
        # Properties and plain attributes take no arguments, so route them by the object alone.
        return getattr(disp._namespace(_choose(disp, None, None, name)), name)
    if entry is not None:
        return _bind(entry[0], disp)
    raise AttributeError(f".chem has no attribute {name!r} for this {kind}")


def _bind(func: Callable[..., Any] | property, disp: _ChemDispatcher) -> Any:
    """Bind a third-party method to the dispatcher, or evaluate a third-party property."""
    if isinstance(func, property):
        return func.__get__(disp, type(disp))
    return types.MethodType(func, disp)


def _bound_call(disp: _ChemDispatcher, name: str, static: Any) -> Callable[..., Any]:
    def call(*args: Any, toolkit: str | None = None, **kwargs: Any) -> Any:
        columns: list[Hashable] | None
        if disp.__chem_kind__ == "series":
            columns = []
        elif name in SCAN_ALL_METHODS or name.startswith(_SCAN_ALL_PREFIXES):
            columns = None
        else:
            columns, args, kwargs = _named_columns(disp, name, args, kwargs)
            if columns is None and name not in SCAN_ALL_BY_DEFAULT_METHODS:
                columns = []
        provider = _choose(disp, columns, toolkit, name)
        target = getattr(disp._namespace(provider), name, _MISSING)
        if target is _MISSING:
            raise AttributeError(f"{provider.name} does not provide .chem.{name}")
        return target(*args, **kwargs)

    call.__name__ = name
    call.__qualname__ = f"chem.{name}"
    call.__doc__ = getattr(static, "__doc__", None)
    return call


def _named_columns(
    disp: _ChemDispatcher, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[list[Hashable] | None, tuple[Any, ...], dict[str, Any]]:
    """Return the column names a DataFrame call names, plus the arguments to forward.

    The column names are ``None`` when the call passes no column argument (or ``None`` for each),
    so that a method in :data:`SCAN_ALL_BY_DEFAULT_METHODS` can tell that from an empty list.
    Iterators passed for a column parameter are turned into lists so that reading
    them here does not leave the provider an exhausted iterator.
    """
    function = None
    for provider in disp.__chem_state__["providers"]:
        static = inspect.getattr_static(_namespace_class(provider, disp.__chem_kind__), name, _MISSING)
        if inspect.isfunction(static):
            function = static
            break
    if function is None:
        return None, args, kwargs
    try:
        bound = inspect.signature(function).bind_partial(None, *args, **kwargs)
    except TypeError:
        # The provider raises its own error for a call that does not match its signature.
        return None, args, kwargs
    columns: list[Hashable] | None = None
    for param, value in list(bound.arguments.items()):
        if param not in COLUMN_PARAMETERS or value is None:
            continue
        if columns is None:
            columns = []
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__") or _is_label(disp, value):
            columns.append(value)
            continue
        if isinstance(value, Iterator):
            value = list(value)
            bound.arguments[param] = value
        columns.extend(value)
    return columns, bound.args[1:], bound.kwargs


def _is_label(disp: _ChemDispatcher, value: Any) -> bool:
    """Whether *value* as a whole is a column label, such as a tuple in a pandas MultiIndex."""
    if not isinstance(value, Hashable):
        return False
    try:
        return any(label == value for label, _dtype in _schema(disp))
    except (TypeError, ValueError):
        return False


def _schema(disp: _ChemDispatcher) -> list[tuple[Any, Any]]:
    """Return ``(label, dtype)`` for every column, keeping each column of a repeated pandas label."""
    obj = disp._obj
    if disp.__chem_library__ == "pandas":
        return list(obj.dtypes.items())
    if disp.__chem_kind__ == "lazyframe":
        return list(obj.collect_schema().items())
    return list(obj.schema.items())


def _owner(state: dict[str, Any], dtype: Any) -> Any:
    for provider in state["providers"]:
        if provider.owns_dtype(dtype):
            return provider
    return None


def _choose(
    disp: _ChemDispatcher, columns: list[Hashable] | None, toolkit: str | None, name: str | None = None
) -> Any:
    """Pick the provider for a call; *columns* ``None`` means every column of a frame.

    Every column involved contributes its toolkit, including each column of a repeated pandas label.
    When no column involved is owned and *toolkit* is ``None``, a method *name* that exactly one
    provider defines goes to that provider; otherwise toolkit resolution chooses.
    """
    state = disp.__chem_state__
    mixed = state["errors"][1]
    owners: dict[str, list[str]] = {}
    chosen: dict[str, Any] = {}
    if disp.__chem_kind__ == "series":
        candidates = [(getattr(disp._obj, "name", None), disp._obj.dtype)]
    else:
        schema = _schema(disp)
        if columns is None:
            candidates = schema
        else:
            dtypes: dict[Hashable, list[Any]] = {}
            for col, dtype in schema:
                dtypes.setdefault(col, []).append(dtype)
            candidates = [
                (col, dtype) for col in columns if isinstance(col, Hashable) and col in dtypes for dtype in dtypes[col]
            ]
    for col, dtype in candidates:
        provider = _owner(state, dtype)
        if provider is not None:
            owners.setdefault(provider.toolkit, []).append(str(col))
            chosen.setdefault(provider.toolkit, provider)
    if len(owners) > 1:
        detail = "; ".join(f"{tk}: {', '.join(cols)}" for tk, cols in owners.items())
        raise mixed(f"this .chem call involves columns from more than one toolkit ({detail})")
    if owners:
        ((owned_toolkit, provider),) = chosen.items()
        if toolkit is not None and toolkit != owned_toolkit:
            raise mixed(
                f"toolkit={toolkit!r} disagrees with the {owned_toolkit} columns "
                f"({', '.join(owners[owned_toolkit])})"
            )
        return provider
    if toolkit is None and name is not None:
        # Looked up on each call, so methods attached with setattr after registration count.
        # cnotebook 4.x attaches its methods to the oepandas and oepolars classes this way.
        kind = disp.__chem_kind__
        definers = [
            p
            for p in state["providers"]
            if inspect.getattr_static(_namespace_class(p, kind), name, _MISSING) is not _MISSING
        ]
        if len(definers) == 1:
            return definers[0]
    return _resolve(state, toolkit)


def _resolve(state: dict[str, Any], toolkit: str | None) -> Any:
    """Choose a provider for objects no provider owns."""
    providers = state["providers"]
    error = state["errors"][0]
    if not providers:
        raise error(f"no .chem provider is registered for {state['library']}")
    if toolkit is not None:
        for provider in providers:
            if provider.toolkit == toolkit:
                return provider
        names = ", ".join(p.name for p in providers)
        raise error(f"no .chem provider for toolkit {toolkit!r} is registered for {state['library']} ({names})")
    if len(providers) == 1:
        # With one provider the preference is never consulted, so a preference callable is never run.
        return providers[0]
    preference = state["preference"]
    if callable(preference):
        preference = preference()
    for provider in providers:
        if provider.toolkit == preference:
            return provider
    return providers[0]


# ----------------------------------------------------------------------------------------------------------------------
# Implementations with an explicit accessor name (the conformance suite uses throwaway names)
# ----------------------------------------------------------------------------------------------------------------------


def _host_lock(library: str) -> Any:
    """Return the re-entrant lock that every copy of this module shares for *library*.

    The four package copies share nothing but the host library, so the lock lives in the
    pandas or polars module's namespace; ``dict.setdefault`` makes the first store atomic.
    Without it, two copies registering on different threads could both see no accessor,
    build separate states, and the later dispatcher would orphan the earlier provider.
    """
    _check_library(library)
    module = importlib.import_module(library)
    return vars(module).setdefault("__chem_namespace_lock__", threading.RLock())


def _register_provider(library: str, provider: ChemProvider, accessor: str) -> None:
    _check_library(library)
    if not isinstance(provider.toolkit, str) or not provider.toolkit:
        raise ValueError(f"provider {provider.name!r} needs a toolkit name")
    if library == "polars" and provider.lazyframe_namespace is None:
        raise ValueError(f"polars provider {provider.name!r} needs a lazyframe_namespace")
    with _host_lock(library):
        state = _state(library, accessor, create=True)
        assert state is not None
        providers = state["providers"]
        for index, existing in enumerate(providers):
            if existing.name == provider.name:
                providers[index] = provider
                return
        providers.append(provider)


def _set_default_toolkit(library: str, preference: str | Callable[[], str] | None, accessor: str) -> None:
    _check_library(library)
    if preference is not None and not callable(preference) and not isinstance(preference, str):
        raise TypeError("preference must be a toolkit name, a zero-argument callable, or None")
    with _host_lock(library):
        state = _state(library, accessor, create=True)
        assert state is not None
        state["preference"] = preference


def _register_method(
    library: str, kind: str, name: str, func: Callable[..., Any] | property, overwrite: bool, accessor: str
) -> None:
    _check_library(library)
    if kind not in _KINDS[library]:
        raise ValueError(f"{library} has no {kind} .chem namespace")
    if not name.isidentifier() or name.startswith("_") or hasattr(_ChemDispatcher, name):
        raise ValueError(f"{name!r} cannot be used as a .chem method name")
    with _host_lock(library):
        state = _state(library, accessor, create=True)
        assert state is not None
        methods = state["methods"][kind]
        if name in methods and not overwrite:
            raise ValueError(f".chem.{name} is already registered; pass overwrite=True to replace it")
        methods[name] = (func, overwrite)


def _chem_namespace_errors(library: str, accessor: str) -> tuple[Any, Any]:
    try:
        state = _state(library, accessor, create=False)
    except ModuleNotFoundError:
        state = None
    if state is None:
        return ChemNamespaceError, MixedToolkitError
    error, mixed = state["errors"]
    return error, mixed


def _providers(library: str, accessor: str) -> tuple[ChemProvider, ...]:
    try:
        state = _state(library, accessor, create=False)
    except ModuleNotFoundError:
        return ()
    return () if state is None else tuple(state["providers"])


# ----------------------------------------------------------------------------------------------------------------------
# Public API (protocol v1)
# ----------------------------------------------------------------------------------------------------------------------


def register_provider(library: Literal["pandas", "polars"], provider: ChemProvider) -> None:
    """Register *provider* for ``.chem`` on *library*, installing the dispatcher on first use.

    Registering a provider whose name is already registered replaces it in place; accessor
    instances created before the replacement use the new provider too.

    :param library: ``"pandas"`` or ``"polars"``.
    :param provider: The provider record.
    :raises ImportError: If ``.chem`` is held by a class that does not implement protocol v1, or
        a release of oepandas or oepolars that predates protocol v1 is installed for *library*.
    :raises ValueError: If the record is incomplete for *library*.
    """
    _register_provider(library, provider, _ACCESSOR)


def set_default_toolkit(library: str, preference: str | Callable[[], str] | None) -> None:
    """Set the toolkit used for objects no provider owns when several providers are registered.

    :param library: ``"pandas"`` or ``"polars"``.
    :param preference: A toolkit name, a zero-argument callable returning one (called only when
        a call needs it), or ``None`` to fall back to the first registered provider.
    :raises TypeError: If *preference* is neither a string, a callable nor ``None``.
    """
    _set_default_toolkit(library, preference, _ACCESSOR)


def register_series_method(
    library: str, name: str, func: Callable[..., Any] | property, *, overwrite: bool = False
) -> None:
    """Expose *func* as ``series.chem.<name>`` for every toolkit.

    *func* receives the dispatcher as ``self``; the Series is ``self._obj`` (pandas) or
    ``self._series`` (polars). A ``property`` is evaluated on attribute access instead of being
    bound. A provider method of the same name wins unless *overwrite* is true.

    :param library: ``"pandas"`` or ``"polars"``.
    :param name: Method name.
    :param func: The function, or a ``property``.
    :param overwrite: Replace an earlier registration and take precedence over provider methods.
    :raises ValueError: If *name* is registered already and *overwrite* is false, or is reserved.
    """
    _register_method(library, "series", name, func, overwrite, _ACCESSOR)


def register_dataframe_method(
    library: str, name: str, func: Callable[..., Any] | property, *, overwrite: bool = False
) -> None:
    """Expose *func* as ``df.chem.<name>``; the DataFrame is ``self._obj`` (pandas) or ``self._df`` (polars).

    :param library: ``"pandas"`` or ``"polars"``.
    :param name: Method name.
    :param func: The function, or a ``property``.
    :param overwrite: Replace an earlier registration and take precedence over provider methods.
    :raises ValueError: If *name* is registered already and *overwrite* is false, or is reserved.
    """
    _register_method(library, "dataframe", name, func, overwrite, _ACCESSOR)


def register_lazyframe_method(name: str, func: Callable[..., Any] | property, *, overwrite: bool = False) -> None:
    """Expose *func* as ``lf.chem.<name>`` on polars LazyFrames; the LazyFrame is ``self._lf``.

    :param name: Method name.
    :param func: The function, or a ``property``.
    :param overwrite: Replace an earlier registration and take precedence over provider methods.
    :raises ValueError: If *name* is registered already and *overwrite* is false, or is reserved.
    """
    _register_method("polars", "lazyframe", name, func, overwrite, _ACCESSOR)


def chem_namespace_errors(library: str) -> tuple[type[ChemNamespaceError], type[MixedToolkitError]]:
    """Return the error classes the active ``.chem`` accessor raises for *library*.

    The classes belong to whichever package installed the accessor first, so catch these
    (or ``TypeError`` for mixed toolkits) instead of a particular package's classes.

    :param library: ``"pandas"`` or ``"polars"``.
    :returns: ``(ChemNamespaceError, MixedToolkitError)`` of the active accessor.
    """
    return _chem_namespace_errors(library, _ACCESSOR)


def providers(library: str) -> tuple[ChemProvider, ...]:
    """Return the providers registered for *library*, in registration order.

    :param library: ``"pandas"`` or ``"polars"``.
    :returns: The provider records; empty when none is registered or the library is not installed.
    """
    return _providers(library, _ACCESSOR)
