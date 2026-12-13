import gzip
import os
import stat

import pytest
from rdkit import Chem

from rdpolars._writers import atomic_path, resolve_output_format, write_molecules
from rdpolars.exceptions import UnsupportedFileFormat
from rdpolars.util import FileFormat
from tests._util import make_mol


class TestResolveOutputFormat:
    @pytest.mark.parametrize(
        ("path", "default", "expected"),
        [("a.sdf", "smiles", FileFormat("sdf", False)), ("a.smi", "sdf", FileFormat("smiles", False)),
         ("a.txt", "sdf", FileFormat("sdf", False)), ("a", "smiles", FileFormat("smiles", False)),
         ("a.sdf.gz", "smiles", FileFormat("sdf", True)), ("a.gz", "sdf", FileFormat("sdf", True))],
    )
    def test_extension_wins_else_default(self, path, default, expected):
        assert resolve_output_format(path, default) == expected

    @pytest.mark.parametrize("path", ["a.oeb", "a.oeb.gz", "a.oedb", "a.mol2"])
    def test_unwritable(self, path):
        with pytest.raises(UnsupportedFileFormat):
            resolve_output_format(path, "sdf")


def _unkekulizable():
    """A molecule the SD writer cannot kekulize, so writing it raises."""
    return Chem.MolFromSmiles("c1cccc1", sanitize=False)


class TestWriteMolecules:
    def test_stored_molecules_unchanged(self, tmp_path):
        mol = make_mol("CCO", "a\nb")
        write_molecules(tmp_path / "x.smi", [mol], default_format="smiles")
        assert (tmp_path / "x.smi").read_text() == "CCO a b\n"
        assert mol.GetProp("_Name") == "a\nb"

    def test_pdb_and_inchi(self, tmp_path):
        write_molecules(tmp_path / "x.pdb", [make_mol("CCO", "eth")], default_format="sdf")
        assert "COMPND    eth" in (tmp_path / "x.pdb").read_text()
        write_molecules(tmp_path / "x.inchi", [make_mol("CCO")], default_format="sdf")
        assert (tmp_path / "x.inchi").read_text() == "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3\n"

    def test_writer_options_reach_smiles_writer(self, tmp_path):
        write_molecules(tmp_path / "x.smi", [make_mol("C[C@H](N)O")], default_format="smiles",
                        writer_options={"isomericSmiles": False})
        assert (tmp_path / "x.smi").read_text() == "CC(N)O\n"

    def test_conf_id_writes_one_conformer(self, tmp_path):
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(make_mol("CCO"))
        AllChem.EmbedMultipleConfs(mol, 3, randomSeed=11)
        write_molecules(tmp_path / "c.sdf", [mol], default_format="sdf", writer_options={"confId": 1})
        assert (tmp_path / "c.sdf").read_text().count("$$$$") == 1

    @pytest.mark.parametrize("options", [{"bogus": 1}, {"forceV3000": "yes"}])
    def test_bad_sdf_options_raise_type_error(self, tmp_path, options):
        with pytest.raises(TypeError, match="writer_options"):
            write_molecules(tmp_path / "x.sdf", [], default_format="sdf", writer_options=options)
        assert not (tmp_path / "x.sdf").exists()

    @pytest.mark.parametrize("name", ["x.smi", "x.cxsmiles", "x.pdb", "x.inchi"])
    def test_bad_options_for_other_formats_raise_before_writing(self, tmp_path, name):
        with pytest.raises(TypeError, match="writer_options"):
            write_molecules(tmp_path / name, [], default_format="sdf", writer_options={"bogus": 1})
        assert not (tmp_path / name).exists()


class TestAtomicWrites:
    def test_temp_directory_is_private_while_writing(self, tmp_path):
        with atomic_path(tmp_path / "out.txt") as tmp:
            assert stat.S_IMODE(tmp.parent.stat().st_mode) == 0o700
            tmp.write_text("x")

    def test_failed_write_keeps_existing_file_and_leaves_no_temp_files(self, tmp_path):
        path = tmp_path / "out.sdf"
        path.write_text("old\n")
        with pytest.raises(Exception, match="kekulize|Kekulize"):
            write_molecules(path, [make_mol("CCO"), _unkekulizable()], default_format="sdf")
        assert path.read_text() == "old\n"
        assert [p.name for p in tmp_path.iterdir()] == ["out.sdf"]

    def test_failed_write_creates_no_file(self, tmp_path):
        with pytest.raises(Exception, match="kekulize|Kekulize"):
            write_molecules(tmp_path / "new.sdf", [_unkekulizable()], default_format="sdf")
        assert list(tmp_path.iterdir()) == []

    def test_keeps_permissions(self, tmp_path):
        path = tmp_path / "out.smi"
        path.write_text("old\n")
        path.chmod(0o640)
        write_molecules(path, [make_mol("CCO")], default_format="smiles")
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
        assert path.read_text() == "CCO\n"

    def test_symlink_destination_replaces_its_target(self, tmp_path):
        target = tmp_path / "real.smi"
        target.write_text("old\n")
        link = tmp_path / "link.smi"
        link.symlink_to(target)
        write_molecules(link, [make_mol("CCO")], default_format="smiles")
        assert link.is_symlink() and os.readlink(link) == str(target)
        assert target.read_text() == "CCO\n"

    def test_gzip_from_suffix(self, tmp_path):
        path = tmp_path / "out.smi.gz"
        write_molecules(path, [make_mol("CCO", "eth")], default_format="sdf")
        with gzip.open(path, "rt") as handle:
            assert handle.read() == "CCO eth\n"
