import rdpolars as rdpl

EXPECTED = {
    "__version__", "MoleculeType", "MoleculeTypeKind", "QueryType", "QueryFormat", "DisplayType", "MolDisplay",
    "FingerprintType", "RDPolarsError", "FileError", "UnsupportedFileFormat", "InvalidSMARTS", "InvalidMolecule",
    "LazyOperationError", "UnsupportedOptionError", "extensions", "namespaces", "chem_namespace_errors",
    "from_pandas", "read_molecule_csv", "read_parquet", "read_sdf", "read_smi", "scan_molecule_csv",
    "scan_parquet", "scan_sdf", "scan_smi",
}


def test_all_matches_expected_exports():
    assert set(rdpl.__all__) == EXPECTED


def test_every_export_resolves():
    for name in rdpl.__all__:
        assert hasattr(rdpl, name), name
