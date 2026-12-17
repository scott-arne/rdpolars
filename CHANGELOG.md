# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-12-17

### Fixed

- `read_sdf` no longer warns about, or adds a column for, an SD tag that duplicates the generated Title column or is empty (for example the `Title` tag many SD files carry)

## [1.0.0] - 2026-12-13

First release: chemistry-aware Polars DataFrames with RDKit molecules, mirroring the oepolars API.

### Added

- Polars extension types over `pl.Object` with the oepolars token mechanism: `MoleculeType` (`rdmolecule`,
  `Chem.Mol`, with `MoleculeTypeKind`), `QueryType` (`rdquery`, with `QueryFormat`), `DisplayType` (`rddisplay`,
  any object satisfying the `MolDisplay` protocol) and `FingerprintType` (`rdfingerprint`, `ExplicitBitVect`).
- Series, DataFrame and LazyFrame `.chem` namespaces with the oepolars methods (conversion between molecules,
  queries and strings, validity checks, substructure search and filtering, molecule column detection, fingerprints
  and similarity, writers), installed through the shared `.chem` namespace (protocol v1) so frames can hold
  rdpolars and oepolars columns side by side.
- Readers `read_sdf`, `read_smi`, `read_molecule_csv` and `read_parquet` with their `scan_*` forms, writers
  `write_sdf`, `write_smi`, `write_molecule_csv` and `write_parquet` that replace a destination atomically, and
  `from_pandas` for rdpandas columns.
- Parquet storage of molecule columns as `Mol.ToBinary()` with every property, so titles and SD tags survive a
  round trip.
- The `fingerprint` module: `path` (the default), `circular` and `maccs` fingerprints through RDKit generators,
  NumPy conversion, RDKit FPS hex strings, `fpdist` and the oepolars comparison metrics through
  `get_comparison_metric`.
- `extensions.register_series_method` and `register_dataframe_method` for third-party `.chem` methods.
- Keyword-only `reader_options`, `writer_options`, `smiles_options` and `fingerprint_options` dicts that pass RDKit
  settings through.
- `UnsupportedOptionError` (a `ValueError`) for OpenEye-only parameter values, naming the RDKit option to use.
