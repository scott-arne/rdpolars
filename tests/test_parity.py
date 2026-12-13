import inspect

import rdpolars as rdpl
from rdpolars import fingerprint, util
from rdpolars.namespaces import DataFrameChemNamespace, LazyFrameChemNamespace, SeriesChemNamespace


def _public(obj):
    return {n for n in dir(obj) if not n.startswith("_")}


TOP_LEVEL = {
    "MoleculeType", "MoleculeTypeKind", "QueryType", "QueryFormat", "DisplayType", "FingerprintType",
    "FileError", "UnsupportedFileFormat", "InvalidSMARTS", "InvalidMolecule", "LazyOperationError", "extensions",
    "from_pandas", "read_molecule_csv", "read_parquet", "read_sdf", "read_smi",
    "scan_molecule_csv", "scan_parquet", "scan_sdf", "scan_smi",
}
FINGERPRINT = {"fingerprint_maker", "make_fingerprints", "make_numpy_fingerprints", "to_numpy_fp",
               "iterable_to_numpy_fps", "fpdist", "get_comparison_metric"}
UTIL = {"is_gz", "mol_to_bytes", "bytes_to_mol", "get_format", "FileFormat"}
SERIES = {"metadata", "token", "deepcopy", "as_molecule", "as_query", "is_valid", "to_smiles",
          "substructure_search", "substructure_filter", "copy_molecules", "create_fingerprints",
          "create_numpy_fingerprints", "copy_fingerprints", "fp_num_bits", "to_hex_strings", "fp_to_numpy",
          "tanimoto", "jaccard", "pdist"}
DATAFRAME = {"with_token", "as_molecule", "as_query", "filter_valid", "substructure_search", "substructure_filter",
             "detect_molecule_columns", "write_sdf", "write_smi", "write_molecule_csv", "write_parquet"}
LAZYFRAME = {"has_molecule_columns", "molecule_columns", "to_smiles", "substructure_search", "substructure_filter",
             "filter_valid", "as_molecule", "as_query", "detect_molecule_columns"}
OPENEYE_ONLY = {"DesignUnitType", "read_oeb", "read_oedb", "read_oedu", "scan_oeb", "scan_oedb", "scan_oedu",
                "copy_design_units", "get_ligands", "get_proteins", "get_components", "as_design_unit",
                "write_oeb", "write_oedb", "write_oedu"}


class TestParityTable:
    def test_top_level(self):
        assert set(rdpl.__all__) >= TOP_LEVEL

    def test_fingerprint_module(self):
        assert {n for n in _public(fingerprint) if callable(getattr(fingerprint, n))} >= FINGERPRINT

    def test_util_module(self):
        assert _public(util) >= UTIL

    def test_series_namespace(self):
        assert _public(SeriesChemNamespace) == SERIES

    def test_dataframe_namespace(self):
        assert _public(DataFrameChemNamespace) == DATAFRAME

    def test_lazyframe_namespace(self):
        assert _public(LazyFrameChemNamespace) == LAZYFRAME

    def test_openeye_only_names_absent_everywhere(self):
        for obj in (rdpl, SeriesChemNamespace, DataFrameChemNamespace, LazyFrameChemNamespace):
            assert not (OPENEYE_ONLY & _public(obj)), obj

    def test_parameter_names_and_positions_match_oepolars(self):
        """F4 rule 2: names and positions are kept; RDKit option dicts are appended keyword-only."""
        sig = inspect.signature(SeriesChemNamespace.create_fingerprints)
        assert list(sig.parameters)[:7] == ["self", "fptype", "num_bits", "min_distance", "max_distance",
                                            "atom_type", "bond_type"]
        assert sig.parameters["fingerprint_options"].kind is inspect.Parameter.KEYWORD_ONLY
        sig = inspect.signature(rdpl.read_sdf)
        assert list(sig.parameters)[:10] == ["filepath", "flavor", "molecule_column", "title_column", "sd_data",
                                             "usecols", "numeric_columns", "molecule_type", "no_title",
                                             "reader_options"]
