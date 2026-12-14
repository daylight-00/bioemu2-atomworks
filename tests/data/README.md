# Parity fixtures

The [parity tests](../test_parity.py) use these structures, frozen System
declarations and local CCD records. The AtomWorks package supplies the parser.

| file | entry | note |
|---|---|---|
| `6lyz.bcif` | PDB 6LYZ | Lysozyme, BinaryCIF, four disulfides |
| `2hhb.cif.gz` | PDB 2HHB | Hemoglobin with heme |
| `4q8n.cif.gz` | PDB 4Q8N | Zinc and one disulfide |
| `1a8o.cif` | PDB 1A8O | Four selenomethionines (`MSE`) and one disulfide |
| `1qfe.pdb.gz` | PDB 1QFE | Two protein–ligand links |
| `1h3x.cif.gz` | PDB 1H3X | Two branched glycans and four deposited disulfides |

## Independent references

The first four entries come from AtomWorks' test data. In 1A8O the atom
`ASP A 2 CG` retains its deposited label `CG`. AtomWorks' own test copy
renames it `XYZ` to exercise an unknown heavy atom, which AtomWorks 3.0 rejects.

The first four System YAMLs use frozen chain records from
[esmfold2-atomworks at `089f0a1`](https://github.com/daylight-00/esmfold2-atomworks/tree/089f0a1efa4b8e5e0498083798fcec33e1992250/tests/data/gold).
Modification indices were converted to one-based
positions. Disulfide pairs come directly from the deposited `_struct_conn`
label IDs, including 6LYZ (6–127, 30–115, 64–80, 76–94), 1A8O (48–68)
and 4Q8N (264–283). No adapter output was used to build them. The HEM, MSE and ZN
files are RCSB CCD records cached by BioEmu2 for offline tests.

The 1QFE PDB file is the AtomWorks `tests/data/io/1qfe.pdb` fixture at
`fcf7af8c`. Its two linked DHS components use
one-monomer native branches to let the template omit the leaving atom.
[1H3X](https://files.rcsb.org/download/1H3X.cif.gz) is the deposited mmCIF.
The two gold YAMLs come from RCSB mmCIF entity and explicit connection
records, with local residue positions for nonpolymers. All six inputs
use the same adapter defaults for covalent links and disulfides.
The additional CCD files come from RCSB.

## Native Fc example

[`gold/fc.yaml`](gold/fc.yaml) is a separate `System.to_yaml` export from BioEmu2's
[`sample_a_glycoprotein.py`](https://github.com/microsoft/bioemu2/blob/8d4a2b7238716a94543ceaf411dfe32f99c1ae7c/examples/sample_a_glycoprotein.py).
The example uses FUC and six disulfides. The deposit uses FUL and four.
The example round trip uses native topology with synthetic coordinates.
