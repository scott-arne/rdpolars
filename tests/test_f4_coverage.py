"""Every F4 row that applies to rdpolars has a TestF4<Row> class (spec F5/G4: one test per row)."""

import contextlib
import importlib
import inspect

import pytest

APPLICABLE_ROWS = [
    "MoleculeFormat", "ReaderWriterFlavor", "SmilesFlavor", "SdData", "Title", "MoleculeType", "QueryFormat",
    "Pattern", "AdjustH", "FingerprintParameters", "AtomBondType", "Desalt", "Metric", "HexStrings",
    "OpenEyeOnlyFunctions", "Parquet", "DetectMoleculeColumns", "FromPandas",
]
# Rows whose parameter oepolars 0.5.0 does not have (F4 rule 1); rdpandas covers them.
NOT_APPLICABLE = {
    "cx": "read_smi has no cx parameter in oepolars",
    "add_smiles/add_inchi_key": "oepolars has no such functions",
    "conformer_test": "oepolars read_sdf has no conformer_test",
}


F4_MODULES = ["types", "fingerprint", "io", "series", "frames"]


def _modules():
    modules = [importlib.import_module(f"tests.test_parameter_compat_{name}") for name in F4_MODULES]
    # Without OpenEye the module skips at import; its TestF4MetricAgainstOpenEye class is then not needed.
    with contextlib.suppress(pytest.skip.Exception):
        modules.append(importlib.import_module("tests.test_fingerprint_openeye_metrics"))
    return modules


def _classes():
    return {
        name
        for module in _modules()
        for name, _ in inspect.getmembers(module, inspect.isclass)
        if name.startswith("TestF4")
    }


def test_every_applicable_row_has_a_class():
    names = _classes()
    missing = [row for row in APPLICABLE_ROWS if not any(n.startswith(f"TestF4{row}") for n in names)]
    assert missing == []


def test_not_applicable_rows_are_documented():
    assert set(NOT_APPLICABLE) == {"cx", "add_smiles/add_inchi_key", "conformer_test"}
