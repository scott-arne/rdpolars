"""rdpolars and oepolars share one .chem accessor in both import orders (spec E1, G4)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _oepolars_has_protocol() -> bool:
    """Check for oepolars 0.6.0's _chem_namespace.py without importing oepolars.

    Importing an older oepolars would register its own ``.chem`` in this test process.
    """
    spec = importlib.util.find_spec("oepolars")
    if spec is None or not spec.submodule_search_locations:
        return False
    return any((Path(p) / "_chem_namespace.py").exists() for p in spec.submodule_search_locations)


try:
    import openeye.oechem  # noqa: F401  (importing OpenEye registers nothing with polars)

    HAVE_OPENEYE = True
except ImportError:
    HAVE_OPENEYE = False

pytestmark = pytest.mark.skipif(
    not HAVE_OPENEYE or not _oepolars_has_protocol(),
    reason="needs OpenEye and an oepolars that implements the shared chem namespace (0.6.0)",
)

SCRIPT = """
import polars as pl
import {first}
import {second}
from openeye import oechem
from rdkit import Chem
import oepolars as oepl
import rdpolars as rdpl

oe_mol = oechem.OEGraphMol()
oechem.OESmilesToMol(oe_mol, "CCO")
rd = pl.Series("rd", [Chem.MolFromSmiles("c1ccccc1")], dtype=rdpl.MoleculeType())
oe = pl.Series("oe", [oe_mol], dtype=oepl.MoleculeType())
assert rd.chem.to_smiles().to_list() == ["c1ccccc1"]
assert oe.chem.to_smiles().to_list() == ["CCO"]

df = pl.DataFrame([rd, oe])
_, mixed = rdpl.chem_namespace_errors("polars")
try:
    df.chem.filter_valid(["rd", "oe"])
except mixed:
    pass
else:
    raise AssertionError("expected MixedToolkitError")
assert df.chem.filter_valid("rd").height == 1

plain = pl.DataFrame({{"smi": ["CCO"]}})
assert plain.chem.as_molecule("smi", toolkit="rdkit").schema["smi"].ext_name() == "rdmolecule"
assert plain.chem.as_molecule("smi", toolkit="openeye").schema["smi"].ext_name() == "molecule"
print("coexistence ok")
"""


@pytest.mark.parametrize(("first", "second"), [("rdpolars", "oepolars"), ("oepolars", "rdpolars")])
def test_both_import_orders(first, second):
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(first=first, second=second)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("coexistence ok")
