# rdpolars

Chemistry-aware Polars DataFrames with RDKit molecules. rdpolars mirrors the oepolars API for
everything RDKit supports and shares the `.chem` namespace with oepolars, dispatching by column dtype.

    import rdpolars as rdpl
    df = rdpl.read_sdf("molecules.sdf")
    df.chem.substructure_search("Molecule", "c1ccccc1")

The registered dtype names are `rdmolecule`, `rdquery`, `rddisplay` and `rdfingerprint`.

## Differences from oepolars

rdpolars keeps the oepolars names, parameter names and positions, so oepolars code that uses no
OpenEye-specific value runs unchanged on RDKit molecules. Where the two toolkits cannot agree,
rdpolars behaves as follows.

- **Parquet files are not interchangeable.** `df.chem.write_parquet` stores each molecule as
  `Mol.ToBinary()` with every property, which keeps titles and SD tags. oepolars cannot read these
  files, and rdpolars cannot read Parquet files written by oepolars.
- **Parquet is the supported serialization.** Pickling a frame with rdpolars columns, or writing it
  with `write_ipc`, does not round-trip: polars cannot serialize extension types over `pl.Object`
  (oepolars columns behave the same). Use `write_parquet` and `read_parquet`/`scan_parquet`.
- **Fingerprint hex is RDKit FPS.** `to_hex_strings` returns RDKit FPS hex (`BitVectToFPSText`),
  which is not interchangeable with OpenEye fingerprint hex. `get_openeye_fp_info`,
  `get_atom_mask` and `get_bond_mask` have no counterpart.
- **Fingerprint types are RDKit's.** `fptype` accepts `path` (the default, also for `None`),
  `circular` and `maccs`; the OpenEye-only `tree` and `lingo` raise `UnsupportedOptionError`.
- **`get_openeye_comparison_metric` is `get_comparison_metric`.** It returns the same
  `(function, is_similarity)` pair for `tanimoto`, `dice`, `cosine`, `euclidean`, `manhattan` and
  `jaccard`.
- **`rdkit` replaces `oeb`.** The binary molecule format is `rdkit` (`Mol.ToBinary()` with every
  property, base64-encoded in strings), in place of `oeb` and `oez`. `oeb`, `oez`, `oedb` and
  `oedu` raise `UnsupportedOptionError`.
- **OpenEye-only values raise.** A parameter whose OpenEye meaning has no RDKit equivalent keeps
  its name and accepts only its neutral value (`flavor=None`, `smiles_flavor=None`,
  `atom_type=None`, `fp_info=None`, and so on); any other value raises
  `rdpolars.exceptions.UnsupportedOptionError`, a `ValueError` that names the parameter and the
  RDKit option to use instead. Integers that stood for OpenEye constants and OpenEye objects are
  never accepted.
- **RDKit settings travel in option dicts.** Keyword-only `reader_options` (passed to
  `ForwardSDMolSupplier` or `SmilesParserParams`), `writer_options` (`SDWriter` settings, or the
  keyword arguments of `MolToSmiles`, `MolToCXSmiles`, `MolToPDBBlock` or `MolToInchi`),
  `smiles_options` (`MolToSmiles`, for `to_smiles` and `write_molecule_csv`) and
  `fingerprint_options` (the RDKit fingerprint generator) take the place of OpenEye flavours and
  masks.
- **No OpenEye file formats or design units.** There is no `read_oeb`, `read_oedb`, `read_oedu`
  or their `scan_*` forms, no `write_oeb`, `write_oedb` or `write_oedu`, and no design-unit type
  or design-unit methods.
