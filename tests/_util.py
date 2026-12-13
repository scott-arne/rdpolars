"""Shared helpers for the rdpolars tests."""

from dataclasses import dataclass

from rdkit import Chem


def make_mol(smiles: str, title: str | None = None, **props: str) -> Chem.Mol:
    """Parse *smiles*, set ``_Name`` to *title* and set each string property."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    if title is not None:
        mol.SetProp("_Name", title)
    for key, value in props.items():
        mol.SetProp(key, value)
    return mol


@dataclass
class FakeDisplay:
    """Minimal object satisfying the MolDisplay protocol."""

    mol: Chem.Mol
    width: float = 200.0
    height: float = 150.0

    def copy(self) -> "FakeDisplay":
        return FakeDisplay(Chem.Mol(self.mol), self.width, self.height)
