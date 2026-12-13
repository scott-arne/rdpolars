# rdpolars

Chemistry-aware Polars DataFrames with RDKit molecules. rdpolars mirrors the oepolars API for
everything RDKit supports and shares the `.chem` namespace with oepolars, dispatching by column dtype.

    import rdpolars as rdpl
    df = rdpl.read_sdf("molecules.sdf")
    df.chem.substructure_search("Molecule", "c1ccccc1")

The registered dtype names are `rdmolecule`, `rdquery`, `rddisplay` and `rdfingerprint`.
