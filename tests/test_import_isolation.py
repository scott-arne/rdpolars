"""Importing and using rdpolars never imports OpenEye, oepolars or rdpandas (spec section 2)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

WORKFLOW = """
import sys
import rdpolars as rdpl
df = rdpl.read_sdf("tests/fixtures/sample.sdf")
df = df.chem.substructure_search("Molecule", "c1ccccc1")
fps = df["Molecule"].chem.create_fingerprints("path", 256, 0, 4)
fps.chem.tanimoto(fps[0])
df.chem.write_sdf(sys.argv[1], molecule_column="Molecule")
loaded = sorted(m for m in sys.modules if m.split(".")[0] in {"openeye", "oepolars", "oepandas", "rdpandas"})
print("LOADED", loaded)
"""


def test_workflow_imports_no_openeye(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", WORKFLOW, str(tmp_path / "out.sdf")],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "LOADED []" in result.stdout
