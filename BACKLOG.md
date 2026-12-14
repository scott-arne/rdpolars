# 2026-12-13: is_gz checks any suffix

rdpolars is_gz checks any suffix, so x.gz.sdf reads as gzip. The brief mandated the code.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: parse_molecule(text, "sdf") returns only the first record

parse_molecule(text, "sdf") returns only the first record; this is undocumented.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: molecule_to_string sdf omits SD properties

molecule_to_string(..., "sdf") carries the title but not SD properties (MolToMolBlock per F4); later writers must use SDWriter.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: D5 whitespace strip has no test

The D5 whitespace strip for SMILES, CXSMILES and InChI has no test.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: FileFormat names are not validated

A directly constructed FileFormat("typo") is not validated; parse falls through to InChI and serialise to the RDKit binary format.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: rdBase.BlockLogs in parse paths is process-global

rdBase.BlockLogs in the rdpolars (and rdpandas) parse paths is process-global, so overlapping threads affect each other's RDKit logging.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: mypy unused-ignore under mypy 2.4.1 on a cold cache

mypy 2.4.1 reports an unused ignore on a cold cache (noted in the Task 42 codex gate).

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 42

# 2026-12-13: maccs with fingerprint_options raises different errors in rdpolars and rdpandas

maccs combined with fingerprint_options raises TypeError in rdpolars (per the brief) but UnsupportedOptionError in rdpandas.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 43

# 2026-12-13: All-zero fingerprints give Jaccard distance 1.0

Two all-zero fingerprints give Jaccard distance 1.0 in both rdpolars and rdpandas (brief formula); this is untested.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 43

# 2026-12-13: Zero-width fingerprints break distance metrics

A zero-width fingerprint (from_hex_string("")) makes Euclidean and Manhattan divide by zero, and Dice and Cosine raise RDKit preconditions.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 43

# 2026-12-13: Readers: molecule_column == title_column and plain-string column arguments

molecule_column == title_column lets the title replace the molecule column (same in oepolars and rdpandas). usecols and numeric_columns given as a plain string iterate characters (oepolars same). Note that spec F4 rule 1 says rdpolars mirrors oepolars choosing the format from the extension, whereas read_sdf and read_smi always use their own parser (per the brief); read_sdf("x.smi") returns an empty frame with skip warnings.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 44

# 2026-12-13: from_pandas without pyarrow degrades categoricals and mixed objects

from_pandas without pyarrow turns categorical into String, and mixed-type object columns still raise (pl.from_pandas also fails).

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 44

# 2026-12-13: fp_to_numpy on a mixed-width column fails in np.vstack

fp_to_numpy on a mixed-width column fails in np.vstack instead of raising "Fingerprint sizes differ".

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 45

# 2026-12-13: _SeriesMetadata docstring is inaccurate

The _SeriesMetadata docstring says entries live only while the Series is alive, but polars caches .chem, so release waits for garbage collection.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 45

# 2026-12-13: rdpolars.extensions lacks register_lazyframe_method

rdpolars.extensions lacks register_lazyframe_method (oepolars 0.6.0 has it); spec E1 mentions LazyFrame for polars, but the brief lists only the Series and DataFrame hooks.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 46

# 2026-12-13: SDF writer_options key spelling forceV3000 versus force_v3000

The SDF writer_options key is forceV3000 in rdpolars but force_v3000 in rdpandas (plan Task 34 versus Task 46 texts). Accept both spellings in both packages.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 46

# 2026-12-13: _check_writer_options wraps only TypeError

rdpolars _check_writer_options wraps only TypeError, so write_smi InChI with writer_options={"options": 5} raises a raw AttributeError (still before any file exists). An invalid InChI writer_options value likewise raises AttributeError, not TypeError.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 46

# 2026-12-13: test_f4_coverage row matching is weak

test_f4_coverage row matching is prefix-based (TestF4Metric would satisfy any row starting with Metric), and test_not_applicable_rows_are_documented compares a constant to a literal, so it cannot fail (tests/test_f4_coverage.py).

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md Task 47

# 2026-12-13: get_openeye_comparison_metric renamed without an alias

get_openeye_comparison_metric was renamed get_comparison_metric with no alias (rdpolars/fingerprint.py:291); spec G3 lists no such row. Add an alias or a G3 row.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md final review

# 2026-12-13: write_parquet raises PanicException on object-backed columns

write_parquet raises polars PanicException (a BaseException) on a frame with FingerprintType, QueryType, DisplayType or plain pl.Object columns (rdpolars/namespaces/dataframe.py:335-341). Run the _is_object_backed check write_molecule_csv already has (lines 309-311). oepolars behaves the same.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md final review

# 2026-12-13: pickle and write_ipc corrupt or panic on rdpolars columns

pickle.dumps/loads of a polars frame yields corrupted rdpolars columns (MoleculeType over Binary holding pointer-like bytes), and write_ipc panics. This is polars behaviour for extensions over Object, the same in oepolars. Document Parquet as the only supported serialization; consider an upstream report.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md final review

# 2026-12-13: No public-API Parquet round-trip test

There is no public-API Parquet round-trip test (df.chem.write_parquet then rdpl.read_parquet); add one.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, cnotebook docs/hyperpowers/plans/2026-12-09-rdkit-engine.md final review

# 2026-12-13: apply_options docstring describes the old unknown-name check

The `apply_options` docstring (rdpolars/_options.py:33-34) still says RDKit parameter objects raise `AttributeError` for unknown names. The function now rejects unknown names itself, because RDKit 2024.09 accepts new attributes silently; read-only attributes still surface through the `AttributeError` path. Reword the docstring to match.

Source: cnotebook docs/hyperpowers/specs/2026-12-09-rdkit-engine-design.md, late-fix review of 2a9ae64
