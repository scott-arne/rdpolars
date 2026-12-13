import base64

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from rdpolars import util
from rdpolars.exceptions import UnsupportedFileFormat
from tests._util import make_mol


class TestIsGz:
    @pytest.mark.parametrize(("path", "expected"), [("a.sdf.gz", True), ("a.SMI.GZIP", True), ("a.sdf", False)])
    def test_is_gz(self, path, expected):
        assert util.is_gz(path) is expected


class TestFormats:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [("smiles", "smiles"), ("smi", "smiles"), ("ism", "smiles"), ("can", "smiles"), ("cxsmiles", "cxsmiles"),
         ("sdf", "sdf"), ("sd", "sdf"), ("mol", "sdf"), (".SDF", "sdf"), ("mol2", "mol2"), ("pdb", "pdb"),
         ("inchi", "inchi"), ("rdkit", "rdkit")],
    )
    def test_names_and_aliases(self, name, expected):
        assert util.get_format(name) == util.FileFormat(expected, False)

    def test_none_means_smiles(self):
        assert util.get_format(None).name == "smiles"

    def test_unknown_name(self):
        with pytest.raises(UnsupportedFileFormat):
            util.get_format("xyz-unknown")

    @pytest.mark.parametrize(("path", "expected"), [("a.sdf", ("sdf", False)), ("a.smi.gz", ("smiles", True)),
                                                    ("dir.v1/a.pdb", ("pdb", False))])
    def test_format_from_path(self, path, expected):
        assert util.format_from_path(path) == util.FileFormat(*expected)

    def test_format_from_path_without_suffix(self):
        with pytest.raises(UnsupportedFileFormat):
            util.format_from_path("molecules")


class TestBinary:
    def test_round_trip_keeps_title_properties_and_conformers(self):
        mol = Chem.AddHs(make_mol("CCO", "ethanol", MW="46.07"))
        AllChem.EmbedMultipleConfs(mol, 2, randomSeed=3)
        back = util.bytes_to_mol(util.mol_to_bytes(mol))
        assert back.GetProp("_Name") == "ethanol"
        assert back.GetProp("MW") == "46.07"
        assert back.GetNumConformers() == 2

    @pytest.mark.parametrize("data", [None, b""])
    def test_missing(self, data):
        assert util.bytes_to_mol(data) is None

    def test_garbage_returns_none(self):
        assert util.bytes_to_mol(b"garbage") is None

    def test_mol_to_bytes_none(self):
        assert util.mol_to_bytes(None) is None


class TestParseAndWrite:
    def test_parse_smiles(self):
        assert util.parse_molecule("CCO", None).GetNumAtoms() == 3

    def test_parse_cxsmiles(self):
        assert util.parse_molecule("C[C@H](F)Cl |&1:1|", "cxsmiles") is not None

    def test_parse_sdf_block(self):
        block = Chem.MolToMolBlock(make_mol("CCO", "ethanol"))
        assert util.parse_molecule(block, "sdf").GetProp("_Name") == "ethanol"

    def test_parse_sdf_record_keeps_sd_tags(self):
        """SD tags become properties, as in rdpandas; MolFromMolBlock would drop them."""
        record = Chem.MolToMolBlock(make_mol("CCO", "ethanol")) + ">  <MW>\n46.07\n\n$$$$\n"
        mol = util.parse_molecule(record, "sdf")
        assert mol.GetProp("_Name") == "ethanol"
        assert mol.GetProp("MW") == "46.07"

    @pytest.mark.parametrize("text", ["not base64!", "Zm9v=garbage", "é"])
    def test_rdkit_format_rejects_text_that_is_not_base64(self, text):
        assert util.parse_molecule(text, "rdkit") is None

    def test_non_utf8_bytes_return_none(self):
        assert util.parse_molecule(b"\xff\xfe", "smiles") is None

    def test_parse_bytes(self):
        assert util.parse_molecule(b"CCO", "smiles").GetNumAtoms() == 3

    def test_parse_inchi(self):
        assert util.parse_molecule("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "inchi").GetNumAtoms() == 3

    def test_rdkit_format_strings_are_base64(self):
        mol = make_mol("CCO", "ethanol")
        text = util.molecule_to_string(mol, "rdkit")
        assert util.bytes_to_mol(base64.b64decode(text)).GetProp("_Name") == "ethanol"
        assert util.parse_molecule(text, "rdkit").GetProp("_Name") == "ethanol"

    def test_invalid_smiles_returns_none(self):
        assert util.parse_molecule("not a smiles", "smiles") is None

    def test_reader_options_reach_the_parser(self):
        mol = util.parse_molecule("[H]C([H])([H])O", "smiles", reader_options={"removeHs": False})
        assert mol.GetNumAtoms() == 5

    def test_write_mol2_is_unsupported(self):
        """F4: mol2 is read only."""
        with pytest.raises(UnsupportedFileFormat):
            util.molecule_to_string(make_mol("CCO"), "mol2")

    def test_write_smiles_with_writer_options(self):
        assert util.molecule_to_string(make_mol("C[C@H](N)O"), "smiles", writer_options={"isomericSmiles": False}) == "CC(N)O"
