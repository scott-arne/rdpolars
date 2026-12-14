"""Conformance suite for the shared ``.chem`` registry (protocol v1).

This file is identical byte for byte in oepandas, oepolars, rdpandas and rdpolars.
The canonical copy is ``oepandas/tests/test_chem_namespace_conformance.py``. Each
package names its own copy of the module in ``tests/chem_namespace_target.py``.
Every test installs stub providers under a throwaway accessor name, so the real
``.chem`` accessor of the package under test is never touched.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from .chem_namespace_target import MODULE_NAME

CN = importlib.import_module(MODULE_NAME)

#: SHA-256 of the canonical ``_chem_namespace.py``. Update it in all four packages when the module changes.
EXPECTED_SHA256 = "e678f6eac47d2ea2da2b8906029454b5e757a7de355c76df2b38cf47f759d7df"

#: Dtypes (by ``str(dtype)``) that the stub providers own, per library and toolkit.
OWNED = {"pandas": {"openeye": "Int64", "rdkit": "boolean"}, "polars": {"openeye": "Int16", "rdkit": "Int8"}}

#: The package whose pre-v1 releases register a plain ``.chem`` accessor, per library.
LEGACY_PACKAGES = {"pandas": "oepandas", "polars": "oepolars"}

#: ``__init__`` of a fake pre-v1 package: it registers a plain ``.chem`` accessor, as oepandas 3.3 does.
LEGACY_INIT = {
    "pandas": (
        "from pandas.api.extensions import register_dataframe_accessor, register_series_accessor\n"
        "class Legacy:\n"
        "    def __init__(self, obj):\n"
        "        self.obj = obj\n"
        "register_series_accessor('chem')(Legacy)\n"
        "register_dataframe_accessor('chem')(Legacy)\n"
    ),
    "polars": (
        "import polars as pl\n"
        "class Legacy:\n"
        "    def __init__(self, obj):\n"
        "        self.obj = obj\n"
        "pl.api.register_series_namespace('chem')(Legacy)\n"
        "pl.api.register_dataframe_namespace('chem')(Legacy)\n"
        "pl.api.register_lazyframe_namespace('chem')(Legacy)\n"
    ),
}


def _series(library: str, kind: str, name: str = "s") -> Any:
    if library == "pandas":
        import pandas as pd

        if kind == "openeye":
            return pd.Series([1, 2], dtype="Int64", name=name)
        if kind == "rdkit":
            return pd.Series([True, False], dtype="boolean", name=name)
        return pd.Series(["a", "b"], dtype=object, name=name)
    import polars as pl

    if kind == "openeye":
        return pl.Series(name, [1, 2], dtype=pl.Int16)
    if kind == "rdkit":
        return pl.Series(name, [1, 2], dtype=pl.Int8)
    return pl.Series(name, ["a", "b"])


def _frame(library: str, **kinds: str) -> Any:
    columns = [_series(library, kind, name) for name, kind in kinds.items()]
    if library == "pandas":
        import pandas as pd

        return pd.concat(columns, axis=1)
    import polars as pl

    return pl.DataFrame(columns)


def _namespaces(tag: str) -> tuple[type, type, type]:
    class SeriesNS:
        def __init__(self, obj: Any) -> None:
            self.obj = obj

        def which(self, *, flag: bool = False) -> tuple[str, bool]:
            return tag, flag

        @property
        def meta(self) -> str:
            return f"{tag}-meta"

    class FrameNS:
        def __init__(self, obj: Any) -> None:
            self.obj = obj

        def which(self, column: str, *, flag: bool = False) -> tuple[str, str]:
            return tag, column

        def pair(self, columns: Any) -> tuple[str, list[str]]:
            return tag, list(columns)

        def detect_molecule_columns(self) -> str:
            return tag

        def filter_valid(self, columns: Any = None, *, inplace: bool = False) -> tuple[str, Any]:
            return tag, columns

        def write_thing(self, path: str, column: str | None = None) -> str:
            return tag

    class LazyNS(FrameNS):
        pass

    return SeriesNS, FrameNS, LazyNS


def _provider(module: ModuleType, library: str, toolkit: str, name: str | None = None) -> Any:
    series_ns, frame_ns, lazy_ns = _namespaces(toolkit)
    owned = OWNED[library][toolkit]
    return module.ChemProvider(
        name=name or f"stub-{toolkit}",
        toolkit=toolkit,
        owns_dtype=lambda dtype: str(dtype) == owned,
        series_namespace=series_ns,
        dataframe_namespace=frame_ns,
        lazyframe_namespace=lazy_ns if library == "polars" else None,
    )


def _register(module: ModuleType, library: str, toolkit: str, accessor: str) -> None:
    module._register_provider(library, _provider(module, library, toolkit), accessor)


def _chem(obj: Any, accessor: str) -> Any:
    return getattr(obj, accessor)


@pytest.fixture(params=["pandas", "polars"])
def library(request: pytest.FixtureRequest) -> str:
    pytest.importorskip(request.param)
    return str(request.param)


@pytest.fixture
def accessor(library: str) -> Iterator[str]:
    name = f"chemtest_{uuid.uuid4().hex[:10]}"
    yield name
    for host in CN._hosts(library).values():
        if name in vars(host):
            delattr(host, name)
        registered = getattr(host, "_accessors", None)
        if isinstance(registered, set):
            registered.discard(name)


@pytest.fixture
def copy_b() -> Iterator[ModuleType]:
    """A second, independent copy of the module, as another package would ship it."""
    name = f"_chem_namespace_copy_{uuid.uuid4().hex[:10]}"
    spec = importlib.util.spec_from_file_location(name, CN.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(name, None)


@pytest.fixture
def both(library: str, accessor: str) -> str:
    """Register an OpenEye stub then an RDKit stub; return the accessor name."""
    _register(CN, library, "openeye", accessor)
    _register(CN, library, "rdkit", accessor)
    return accessor


class TestRegistration:
    """Installing the dispatcher and adding providers to it."""

    def test_first_registration_installs_protocol_accessor(self, library: str, accessor: str) -> None:
        _register(CN, library, "openeye", accessor)
        for host in CN._hosts(library).values():
            assert getattr(host, accessor).__chem_protocol__ == CN.CHEM_PROTOCOL == 1
        assert [p.name for p in CN._providers(library, accessor)] == ["stub-openeye"]

    @pytest.mark.parametrize("first", ["this copy", "other copy"])
    def test_second_copy_joins_the_first_copys_table(
        self, library: str, accessor: str, copy_b: ModuleType, first: str
    ) -> None:
        a, b = (CN, copy_b) if first == "this copy" else (copy_b, CN)
        _register(a, library, "openeye", accessor)
        _register(b, library, "rdkit", accessor)
        assert [p.name for p in CN._providers(library, accessor)] == ["stub-openeye", "stub-rdkit"]
        assert [p.name for p in copy_b._providers(library, accessor)] == ["stub-openeye", "stub-rdkit"]
        assert _chem(_series(library, "openeye"), accessor).which() == ("openeye", False)
        assert _chem(_series(library, "rdkit"), accessor).which() == ("rdkit", False)

    def test_registering_a_name_again_replaces_the_entry(
        self, library: str, accessor: str, copy_b: ModuleType
    ) -> None:
        _register(CN, library, "openeye", accessor)
        copy_b._register_provider(library, _provider(copy_b, library, "openeye"), accessor)
        assert len(CN._providers(library, accessor)) == 1

    def test_replacing_a_provider_reaches_existing_accessors(self, library: str, accessor: str) -> None:
        _register(CN, library, "openeye", accessor)
        chem = _chem(_series(library, "openeye"), accessor)
        assert chem.which() == ("openeye", False)
        series_ns, frame_ns, lazy_ns = _namespaces("replaced")
        replacement = CN.ChemProvider(
            name="stub-openeye",
            toolkit="openeye",
            owns_dtype=lambda dtype: str(dtype) == OWNED[library]["openeye"],
            series_namespace=series_ns,
            dataframe_namespace=frame_ns,
            lazyframe_namespace=lazy_ns if library == "polars" else None,
        )
        CN._register_provider(library, replacement, accessor)
        assert chem.which() == ("replaced", False)
        assert chem.meta == "replaced-meta"
        assert chem._namespace(replacement) is chem._namespace(replacement)

    def test_polars_provider_needs_a_lazyframe_namespace(self, library: str, accessor: str) -> None:
        if library != "polars":
            pytest.skip("polars only")
        series_ns, frame_ns, _ = _namespaces("openeye")
        provider = CN.ChemProvider("bad", "openeye", lambda d: False, series_ns, frame_ns, None)
        with pytest.raises(ValueError, match="lazyframe_namespace"):
            CN._register_provider(library, provider, accessor)

    def test_foreign_accessor_raises_import_error(self, library: str, accessor: str) -> None:
        class Foreign:
            def __init__(self, obj: Any) -> None:
                self.obj = obj

        CN._register_accessor(library, "series", Foreign, accessor)
        with pytest.raises(ImportError, match="protocol v1"):
            _register(CN, library, "openeye", accessor)

    def test_dir_lists_provider_and_third_party_methods(self, library: str, both: str) -> None:
        CN._register_method(library, "series", "extra_probe", lambda self: 1, False, both)
        names = dir(_chem(_series(library, "plain"), both))
        assert {"which", "meta", "extra_probe", "provider_for"} <= set(names)


    def test_concurrent_registration_from_two_copies_keeps_both(
        self, library: str, accessor: str, copy_b: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two copies registering at once on different threads both end up in one state.

        The first copy is held between "no accessor installed" and installing its dispatcher
        until the second copy has started; without the shared lock the second copy builds its
        own state there and the first copy's dispatcher then orphans it.
        """
        import threading
        import time

        second_started = threading.Event()
        real = CN._register_accessor

        def held(*args: Any, **kwargs: Any) -> None:
            second_started.wait(timeout=2)
            time.sleep(0.3)
            real(*args, **kwargs)

        monkeypatch.setattr(CN, "_register_accessor", held)

        def second() -> None:
            second_started.set()
            _register(copy_b, library, "rdkit", accessor)

        first_thread = threading.Thread(target=_register, args=(CN, library, "openeye", accessor))
        second_thread = threading.Thread(target=second)
        first_thread.start()
        time.sleep(0.05)
        second_thread.start()
        first_thread.join(timeout=10)
        second_thread.join(timeout=10)
        assert sorted(p.toolkit for p in CN._providers(library, accessor)) == ["openeye", "rdkit"]
        assert sorted(p.toolkit for p in copy_b._providers(library, accessor)) == ["openeye", "rdkit"]


class TestSeriesDispatch:
    """Series calls go to the owning provider, or to toolkit resolution."""

    def test_owned_dtype_goes_to_its_provider(self, library: str, both: str) -> None:
        assert _chem(_series(library, "openeye"), both).which() == ("openeye", False)
        assert _chem(_series(library, "rdkit"), both).which() == ("rdkit", False)

    def test_toolkit_keyword_is_stripped_before_the_provider(self, library: str, both: str) -> None:
        assert _chem(_series(library, "openeye"), both).which(toolkit="openeye", flag=True) == ("openeye", True)

    def test_disagreeing_toolkit_on_an_owned_series_raises(self, library: str, both: str) -> None:
        with pytest.raises(CN.MixedToolkitError) as info:
            _chem(_series(library, "openeye"), both).which(toolkit="rdkit")
        assert isinstance(info.value, TypeError)

    def test_properties_pass_through(self, library: str, both: str) -> None:
        assert _chem(_series(library, "rdkit"), both).meta == "rdkit-meta"

    def test_unowned_series_uses_explicit_toolkit(self, library: str, both: str) -> None:
        assert _chem(_series(library, "plain"), both).which(toolkit="rdkit") == ("rdkit", False)

    def test_unowned_series_uses_string_preference(self, library: str, both: str) -> None:
        CN._set_default_toolkit(library, "rdkit", both)
        assert _chem(_series(library, "plain"), both).which() == ("rdkit", False)

    def test_callable_preference_is_called_only_when_needed(self, library: str, both: str) -> None:
        calls: list[int] = []

        def preference() -> str:
            calls.append(1)
            return "rdkit"

        CN._set_default_toolkit(library, preference, both)
        assert calls == []
        assert _chem(_series(library, "openeye"), both).which() == ("openeye", False)
        assert calls == []
        assert _chem(_series(library, "plain"), both).which() == ("rdkit", False)
        assert calls == [1]

    def test_single_provider_never_calls_the_preference(self, library: str, accessor: str) -> None:
        _register(CN, library, "openeye", accessor)

        def preference() -> str:
            raise AssertionError("preference called with one provider")

        CN._set_default_toolkit(library, preference, accessor)
        assert _chem(_series(library, "plain"), accessor).which() == ("openeye", False)

    def test_first_provider_is_the_fallback(self, library: str, both: str) -> None:
        assert _chem(_series(library, "plain"), both).which() == ("openeye", False)
        CN._set_default_toolkit(library, "no-such-toolkit", both)
        assert _chem(_series(library, "plain"), both).which() == ("openeye", False)

    def test_explicit_toolkit_without_a_provider_raises(self, library: str, accessor: str) -> None:
        _register(CN, library, "openeye", accessor)
        with pytest.raises(CN.ChemNamespaceError, match="rdkit"):
            _chem(_series(library, "plain"), accessor).which(toolkit="rdkit")

    def test_provider_for_reports_the_choice(self, library: str, both: str) -> None:
        assert _chem(_series(library, "rdkit"), both).provider_for().name == "stub-rdkit"


class TestFrameDispatch:
    """DataFrame and LazyFrame calls route by the owned columns they involve."""

    def test_named_owned_column_goes_to_its_provider(self, library: str, both: str) -> None:
        df = _frame(library, o="openeye", r="rdkit", p="plain")
        assert _chem(df, both).which("r") == ("rdkit", "r")
        assert _chem(df, both).which(column="o") == ("openeye", "o")

    def test_owned_and_unowned_columns_use_the_owned_toolkit(self, library: str, both: str) -> None:
        CN._set_default_toolkit(library, "rdkit", both)
        df = _frame(library, o="openeye", p="plain")
        assert _chem(df, both).pair(["o", "p"]) == ("openeye", ["o", "p"])

    def test_columns_from_two_toolkits_raise(self, library: str, both: str) -> None:
        df = _frame(library, o="openeye", r="rdkit")
        with pytest.raises(CN.MixedToolkitError, match="more than one toolkit"):
            _chem(df, both).pair(["o", "r"])

    def test_disagreeing_toolkit_raises(self, library: str, both: str) -> None:
        df = _frame(library, o="openeye", p="plain")
        with pytest.raises(CN.MixedToolkitError, match="disagrees"):
            _chem(df, both).which("o", toolkit="rdkit")

    def test_no_owned_named_column_uses_toolkit_resolution(self, library: str, both: str) -> None:
        df = _frame(library, o="openeye", p="plain")
        assert _chem(df, both).which("p") == ("openeye", "p")
        assert _chem(df, both).which("p", toolkit="rdkit") == ("rdkit", "p")
        CN._set_default_toolkit(library, "rdkit", both)
        assert _chem(df, both).which("p") == ("rdkit", "p")

    def test_iterator_columns_reach_the_provider_intact(self, library: str, both: str) -> None:
        df = _frame(library, o="openeye", p="plain")
        assert _chem(df, both).pair(c for c in ["o", "p"]) == ("openeye", ["o", "p"])

    def test_scan_all_methods_consider_every_owned_column(self, library: str, both: str) -> None:
        CN._set_default_toolkit(library, "rdkit", both)
        assert _chem(_frame(library, o="openeye", p="plain"), both).detect_molecule_columns() == "openeye"
        assert _chem(_frame(library, p="plain"), both).detect_molecule_columns() == "rdkit"
        mixed = _frame(library, o="openeye", r="rdkit")
        with pytest.raises(CN.MixedToolkitError):
            _chem(mixed, both).detect_molecule_columns()
        with pytest.raises(CN.MixedToolkitError):
            _chem(mixed, both).write_thing("out")

    def test_repeated_labels_from_two_toolkits_raise(self, library: str, both: str) -> None:
        if library != "pandas":
            pytest.skip("pandas only (polars column names are unique)")
        import pandas as pd

        df = pd.concat([_series(library, "openeye", "mol"), _series(library, "rdkit", "mol")], axis=1)
        calls = {
            "positional": lambda: _chem(df, both).which("mol"),
            "keyword": lambda: _chem(df, both).which(column="mol"),
            "list": lambda: _chem(df, both).pair(["mol"]),
            "provider_for": lambda: _chem(df, both).provider_for("mol"),
            "scan-all": lambda: _chem(df, both).detect_molecule_columns(),
            "scan-all prefix": lambda: _chem(df, both).write_thing("out"),
        }
        for label, call in calls.items():
            with pytest.raises(CN.MixedToolkitError, match="more than one toolkit"):
                call()
                pytest.fail(f"{label} call did not raise")

    def test_tuple_label_names_one_column(self, library: str, both: str) -> None:
        if library != "pandas":
            pytest.skip("pandas only (polars column names are strings)")
        import pandas as pd

        df = pd.concat([_series(library, "rdkit", "r"), _series(library, "plain", "p")], axis=1)
        df.columns = pd.MultiIndex.from_tuples([("g", "mol"), ("g", "other")])
        assert _chem(df, both).which(("g", "mol")) == ("rdkit", ("g", "mol"))
        assert _chem(df, both).which(column=("g", "mol")) == ("rdkit", ("g", "mol"))
        assert _chem(df, both).provider_for(("g", "mol")).toolkit == "rdkit"
        assert _chem(df, both).pair([("g", "mol"), ("g", "other")]) == ("rdkit", [("g", "mol"), ("g", "other")])

    def test_lazyframe_dispatch(self, library: str, both: str) -> None:
        if library != "polars":
            pytest.skip("polars only")
        lf = _frame(library, o="openeye", r="rdkit").lazy()
        assert _chem(lf, both).which("r") == ("rdkit", "r")

    def test_filter_valid_routes_by_the_columns_it_names(self, library: str, both: str) -> None:
        df = _frame(library, o="openeye", r="rdkit", p="plain")
        assert _chem(df, both).filter_valid("o") == ("openeye", "o")
        assert _chem(df, both).filter_valid(columns=["r", "p"]) == ("rdkit", ["r", "p"])
        with pytest.raises(CN.MixedToolkitError, match="more than one toolkit"):
            _chem(df, both).filter_valid(["o", "r"])

    def test_filter_valid_without_columns_considers_every_owned_column(self, library: str, both: str) -> None:
        CN._set_default_toolkit(library, "rdkit", both)
        assert _chem(_frame(library, o="openeye", p="plain"), both).filter_valid() == ("openeye", None)
        mixed = _frame(library, o="openeye", r="rdkit")
        with pytest.raises(CN.MixedToolkitError, match="more than one toolkit"):
            _chem(mixed, both).filter_valid()
        with pytest.raises(CN.MixedToolkitError, match="more than one toolkit"):
            _chem(mixed, both).filter_valid(columns=None)

    def test_writers_consider_every_owned_column_even_when_naming_one(self, library: str, both: str) -> None:
        mixed = _frame(library, o="openeye", r="rdkit")
        with pytest.raises(CN.MixedToolkitError, match="more than one toolkit"):
            _chem(mixed, both).write_thing("out", "o")


def _attach(library: str, accessor: str, toolkit: str, kind: str, name: str, *, column: bool = False) -> None:
    """Attach *name* to one provider's namespace class with ``setattr``, as cnotebook 4.x does.

    With *column*, the method's first parameter is ``column``, so the dispatcher sees the column it names.
    """
    (provider,) = [p for p in CN._providers(library, accessor) if p.toolkit == toolkit]

    def method(self: Any, *args: Any, **kwargs: Any) -> tuple[str, tuple[Any, ...]]:
        return toolkit, args

    def column_method(self: Any, column: str) -> tuple[str, tuple[Any, ...]]:
        return toolkit, (column,)

    setattr(getattr(provider, f"{kind}_namespace"), name, column_method if column else method)


class TestMethodsOneProviderDefines:
    """Without an owned column or ``toolkit=``, the only provider defining a method handles it."""

    @pytest.mark.parametrize("preference", [None, "openeye"])
    def test_series_method_reaches_the_only_provider_defining_it(
        self, library: str, both: str, preference: str | None
    ) -> None:
        CN._set_default_toolkit(library, preference, both)
        _attach(library, both, "rdkit", "series", "solo")
        assert _chem(_series(library, "plain"), both).solo() == ("rdkit", ())
        assert _chem(_series(library, "plain"), both).which() == ("openeye", False)

    @pytest.mark.parametrize("preference", [None, "openeye"])
    def test_frame_method_reaches_the_only_provider_defining_it(
        self, library: str, both: str, preference: str | None
    ) -> None:
        CN._set_default_toolkit(library, preference, both)
        df = _frame(library, p="plain")
        chem = _chem(df, both)
        _attach(library, both, "rdkit", "dataframe", "copy_from")
        _attach(library, both, "rdkit", "dataframe", "no_arguments")
        assert chem.copy_from("p", "copy") == ("rdkit", ("p", "copy"))
        assert chem.no_arguments() == ("rdkit", ())
        assert chem.which("p") == ("openeye", "p")

    def test_preferred_toolkit_does_not_capture_a_method_it_lacks(self, library: str, both: str) -> None:
        CN._set_default_toolkit(library, "rdkit", both)
        _attach(library, both, "openeye", "series", "solo")
        _attach(library, both, "openeye", "dataframe", "solo")
        assert _chem(_series(library, "plain"), both).solo() == ("openeye", ())
        assert _chem(_frame(library, o="openeye", p="plain"), both).solo() == ("openeye", ())
        assert _chem(_frame(library, p="plain"), both).which("p") == ("rdkit", "p")

    def test_lazyframe_method_reaches_the_only_provider_defining_it(self, library: str, both: str) -> None:
        if library != "polars":
            pytest.skip("polars only")
        _attach(library, both, "rdkit", "lazyframe", "solo")
        assert _chem(_frame(library, p="plain").lazy(), both).solo() == ("rdkit", ())

    def test_explicit_toolkit_still_wins(self, library: str, both: str) -> None:
        _attach(library, both, "rdkit", "series", "solo")
        plain = _chem(_series(library, "plain"), both)
        assert plain.solo(toolkit="rdkit") == ("rdkit", ())
        with pytest.raises(AttributeError, match="stub-openeye does not provide .chem.solo"):
            plain.solo(toolkit="openeye")

    def test_owned_columns_still_decide(self, library: str, both: str) -> None:
        _attach(library, both, "rdkit", "series", "solo")
        _attach(library, both, "rdkit", "dataframe", "solo", column=True)
        with pytest.raises(AttributeError, match="stub-openeye does not provide .chem.solo"):
            _chem(_series(library, "openeye"), both).solo()
        with pytest.raises(AttributeError, match="stub-openeye does not provide .chem.solo"):
            _chem(_frame(library, o="openeye", p="plain"), both).solo("o")


class TestErrors:
    """Raised classes always belong to the copy that installed the accessor."""

    def test_errors_before_registration_are_this_copys(self, library: str, accessor: str) -> None:
        assert CN._chem_namespace_errors(library, accessor) == (CN.ChemNamespaceError, CN.MixedToolkitError)

    def test_errors_come_from_the_installing_copy(self, library: str, accessor: str, copy_b: ModuleType) -> None:
        _register(copy_b, library, "openeye", accessor)
        _register(CN, library, "rdkit", accessor)
        error, mixed = CN._chem_namespace_errors(library, accessor)
        assert (error, mixed) == (copy_b.ChemNamespaceError, copy_b.MixedToolkitError)
        series_host = CN._hosts(library)["series"]
        assert getattr(series_host, accessor).MixedToolkitError is copy_b.MixedToolkitError
        df = _frame(library, o="openeye", r="rdkit")
        with pytest.raises(TypeError) as info:
            _chem(df, accessor).pair(["o", "r"])
        assert isinstance(info.value, copy_b.MixedToolkitError)
        assert not isinstance(info.value, CN.MixedToolkitError)


class TestThirdPartyMethods:
    """Toolkit-independent methods added by other packages."""

    def test_series_method_receives_the_dispatcher(self, library: str, both: str) -> None:
        s = _series(library, "plain")
        attr = "_obj" if library == "pandas" else "_series"
        CN._register_method(library, "series", "probe", lambda self: getattr(self, attr), False, both)
        assert _chem(s, both).probe() is s

    def test_dataframe_method_receives_the_dispatcher(self, library: str, both: str) -> None:
        df = _frame(library, p="plain")
        attr = "_obj" if library == "pandas" else "_df"
        CN._register_method(library, "dataframe", "probe", lambda self: getattr(self, attr), False, both)
        assert _chem(df, both).probe() is df

    def test_property_is_evaluated_on_access(self, library: str, both: str) -> None:
        s = _series(library, "openeye")
        attr = "_obj" if library == "pandas" else "_series"
        CN._register_method(library, "series", "probe", property(lambda self: getattr(self, attr)), False, both)
        assert _chem(s, both).probe is s
        df = _frame(library, p="plain")
        frame_attr = "_obj" if library == "pandas" else "_df"
        CN._register_method(library, "dataframe", "probe", property(lambda self: getattr(self, frame_attr)), True, both)
        assert _chem(df, both).probe is df

    def test_toolkit_keyword_reaches_third_party_methods(self, library: str, both: str) -> None:
        CN._register_method(library, "series", "probe", lambda self, toolkit=None: toolkit, False, both)
        assert _chem(_series(library, "plain"), both).probe(toolkit="rdkit") == "rdkit"

    def test_duplicate_without_overwrite_raises(self, library: str, both: str) -> None:
        CN._register_method(library, "series", "probe", lambda self: 1, False, both)
        with pytest.raises(ValueError, match="already registered"):
            CN._register_method(library, "series", "probe", lambda self: 2, False, both)
        CN._register_method(library, "series", "probe", lambda self: 3, True, both)
        assert _chem(_series(library, "plain"), both).probe() == 3

    def test_provider_method_wins_unless_overwrite(self, library: str, both: str) -> None:
        CN._register_method(library, "series", "which", lambda self: "third-party", False, both)
        assert _chem(_series(library, "openeye"), both).which() == ("openeye", False)
        CN._register_method(library, "series", "which", lambda self: "third-party", True, both)
        assert _chem(_series(library, "openeye"), both).which() == "third-party"

    def test_reserved_names_are_rejected(self, library: str, both: str) -> None:
        for name in ("provider_for", "_private", "not an identifier"):
            with pytest.raises(ValueError):
                CN._register_method(library, "series", name, lambda self: 1, False, both)

    def test_lazyframe_method(self, library: str, both: str) -> None:
        if library != "polars":
            pytest.skip("polars only")
        lf = _frame(library, p="plain").lazy()
        CN._register_method(library, "lazyframe", "probe", lambda self: self._lf, False, both)
        assert _chem(lf, both).probe() is lf


class TestLegacyPackages:
    """A pre-v1 package cannot replace the dispatcher, whichever of the two is imported first.

    Each case runs in a fresh interpreter with a fake package first on ``sys.path`` and
    registers under the real ``chem`` name, since that is the name pre-v1 packages take.
    """

    @staticmethod
    def _run(library: str, tmp_path: Path, *, upgraded: bool, legacy_first: bool) -> dict[str, str]:
        package = LEGACY_PACKAGES[library]
        root = tmp_path / package
        root.mkdir()
        (root / "__init__.py").write_text("" if upgraded else LEGACY_INIT[library])
        if upgraded:
            (root / "_chem_namespace.py").write_text("")
        code = (
            "import importlib.util, sys\n"
            f"sys.path.insert(0, {str(tmp_path)!r})\n"
            f"spec = importlib.util.spec_from_file_location('cn_legacy_probe', {CN.__file__!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['cn_legacy_probe'] = module\n"
            "spec.loader.exec_module(module)\n"
            "class NS:\n"
            "    def __init__(self, obj):\n"
            "        self.obj = obj\n"
            "provider = module.ChemProvider('stub', 'rdkit', lambda dtype: False, NS, NS, NS)\n"
            "def protocol():\n"
            f"    accessor = getattr(module._hosts({library!r})['series'], 'chem', None)\n"
            "    return 'absent' if accessor is None else str(getattr(accessor, '__chem_protocol__', 'legacy'))\n"
            f"if {legacy_first!r}:\n"
            f"    import {package}\n"
            "try:\n"
            f"    module.register_provider({library!r}, provider)\n"
            "    print('error: none')\n"
            "except ImportError as exc:\n"
            "    print('error:', exc)\n"
            "print('after registration:', protocol())\n"
            f"import {package}\n"
            "print('after import:', protocol())\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        return dict(line.split(": ", 1) for line in result.stdout.splitlines())

    def test_legacy_package_imported_first_is_rejected(self, library: str, tmp_path: Path) -> None:
        out = self._run(library, tmp_path, upgraded=False, legacy_first=True)
        assert "protocol v1" in out["error"] and LEGACY_PACKAGES[library] in out["error"]
        assert out["after registration"] == out["after import"] == "legacy"

    def test_legacy_package_imported_later_is_rejected(self, library: str, tmp_path: Path) -> None:
        out = self._run(library, tmp_path, upgraded=False, legacy_first=False)
        assert "protocol v1" in out["error"] and LEGACY_PACKAGES[library] in out["error"]
        # The provider fails before installing anything, so its package's import fails as a whole.
        assert out["after registration"] == "absent"

    def test_upgraded_package_is_accepted(self, library: str, tmp_path: Path) -> None:
        out = self._run(library, tmp_path, upgraded=True, legacy_first=False)
        assert out == {"error": "none", "after registration": "1", "after import": "1"}


class TestNamespacePackages:
    """A directory named like a pre-v1 package but holding no ``__init__.py`` is not a release.

    Such a directory is on ``sys.path`` when Python starts in the parent of a source checkout.
    A unique package name stands in for the real one, which may be installed or imported here.
    """

    def test_plain_directory_is_ignored(self, library: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        name = f"cn_plain_{uuid.uuid4().hex[:10]}"
        (tmp_path / name).mkdir()
        monkeypatch.setitem(CN._LEGACY_PACKAGES, library, name)
        monkeypatch.syspath_prepend(str(tmp_path))
        try:
            CN._check_legacy_package(library)
            importlib.import_module(name)
            assert getattr(sys.modules[name], "__file__", None) is None
            CN._check_legacy_package(library)
        finally:
            sys.modules.pop(name, None)

    def test_regular_package_without_the_module_is_still_rejected(
        self, library: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name = f"cn_legacy_{uuid.uuid4().hex[:10]}"
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("")
        monkeypatch.setitem(CN._LEGACY_PACKAGES, library, name)
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ImportError, match="protocol v1"):
            CN._check_legacy_package(library)


class TestModuleCopy:
    """The module is the canonical copy and stays free of eager library imports."""

    def test_module_matches_the_canonical_hash(self) -> None:
        digest = hashlib.sha256(Path(CN.__file__).read_bytes()).hexdigest()
        assert digest == EXPECTED_SHA256

    @pytest.mark.parametrize(("target", "other"), [("pandas", "polars"), ("polars", "pandas")])
    def test_registering_one_library_does_not_import_the_other(self, target: str, other: str) -> None:
        pytest.importorskip(target)
        code = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('cn_isolated', {CN.__file__!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['cn_isolated'] = module\n"
            "spec.loader.exec_module(module)\n"
            "assert 'pandas' not in sys.modules and 'polars' not in sys.modules, 'module import pulled a library'\n"
            f"module._state({target!r}, 'chem_isolation_probe', create=True)\n"
            f"assert {other!r} not in sys.modules, 'registering {target} imported {other}'\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
