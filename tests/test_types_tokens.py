import polars as pl
import pytest

import rdpolars as rdpl
from tests._util import make_mol


def _frame(token, n=3):
    return pl.DataFrame([
        pl.Series("mol", [make_mol("CCO") for _ in range(n)], dtype=rdpl.MoleculeType(token)),
        pl.Series("x", list(range(n))),
    ])


def test_token_property_and_default():
    assert rdpl.MoleculeType().token is None
    assert rdpl.MoleculeType("abc").token == "abc"
    assert rdpl.QueryType("q").token == "q"
    assert rdpl.DisplayType("d").token == "d"
    assert rdpl.FingerprintType("f").token == "f"


@pytest.mark.parametrize(
    "op",
    [
        lambda df: df.filter(pl.col("x") > 0),
        lambda df: df.select(pl.col("mol").alias("m2")).rename({"m2": "mol"}),
        lambda df: df.with_columns(y=pl.col("x") * 2),
        lambda df: df.sort("x", descending=True),
        lambda df: df.head(2),
        lambda df: pl.concat([df, df]),
        lambda df: df.join(pl.DataFrame({"x": [0, 1, 2], "z": [1, 2, 3]}), on="x"),
    ],
)
def test_token_survives_frame_operations(op):
    out = op(_frame("tok"))
    assert out.schema["mol"].token == "tok"
    assert out.schema["mol"].ext_name() == "rdmolecule"
