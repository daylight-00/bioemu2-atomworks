# 01 — The adapter

```text
AtomWorks ── adapt ──► AdaptedInput ──► BioEmu2 ──► MDTraj ──► Biotite
```

[`adapt`](../src/bioemu2_atomworks/data/atomworks_to_system.py) returns
`system`, `msa`, `contacts`, `identity`, `msa_source` and an initially unbound
`mode`. BioEmu2 consumes the first three. The remaining fields let a session
check conditioning and recover the source labels (D-001, D-002).

## File inputs

`parse_structure(path, config=...)`, the inference engine and the CLI share
one AtomWorks configuration. The default requests `covale` and `disulf` from
`_struct_conn`. AtomWorks still selects conformers and applies symmetry and
distance filters. For BinaryCIF the adapter converts numeric connection
residue IDs to text in memory so AtomWorks can match them to its atom labels.
The adapter never infers disulfides from coordinates.

Pass a preset name or a mapping of `ParseConfig` fields. Both keep the
adapter's connection policy unless the mapping sets
`add_bond_types_from_struct_conn`. A complete `ParseConfig` is used as supplied.
For example, `ParseConfig()` uses AtomWorks' own defaults, which currently
request only `covale`. Unknown fields raise an error.

Both `sample` and `parity` accept `--parse-config` with a preset name or a JSON
object. For example, this avoids building assemblies while keeping disulfides.

```bash
export BIOEMU2_CCD_CACHE="$PWD/tests/data/ccd"
python -m bioemu2_atomworks.cli parity tests/data/1h3x.cif.gz tests/data/gold/1h3x.yaml \
  --parse-config '{"build_assembly":null}'
```

Pass `parse_config=` to `BioEmu2InferenceEngine` or replace that setting for
one `run`. File results and NPZ archives record `atomworks.version` and
`atomworks.parse_config` in metadata. The latter lists changes from that
AtomWorks version's defaults, or `"default"` if none changed. The parity CLI
prints the same information. For arrays and pre-parsed pairs, the caller
can record `data.loading.parse_provenance(config)` at parse time.

By default `parse_structure` selects the first model of the asymmetric unit.
Variable-topology model lists raise an error. Select a model explicitly with
the parser or pass a prepared pair. The parser can remove waters and
crystallization aids and complete missing atoms before the adapter sees them.
`identity.dropped_water` covers only waters that reached `adapt`.

## Structure declarations

| Input | Interpretation | Decision |
|---|---|---|
| `chain_type`, chain record or `chain_kinds` | One consistent kind for the whole chain | D-002 |
| `chain_id` or `chain_iid` | Key used to bind all caller declarations | D-002 |
| `chain_info` | Full sequence, residue names and aligned positions | D-003 |
| `ligands` and `atoms.bonds` | Verified identities and explicit single links | D-004 |
| `msa` and `contacts` | Native conditioning, keyed by source chain | D-005 |

### One key per molecule

Use `chain_id` for an asymmetric unit. Choose `chain_key="chain_iid"` for
assembly copies sharing a chain ID. Supply `chain_info` by shared chain ID
or by copy ID. Supplying both for a copy raises an error.
Native IDs preserve unique alphanumeric
keys of one to four characters. Other keys receive available `X1`, `X2`, …
labels in sorted key order. The [identity map](../src/bioemu2_atomworks/data/identity.py)
tracks the resulting native chain order, including merged copies.

| AtomWorks chain type | Declaration | Handling |
|---|---|---|
| `POLYPEPTIDE_L` | `protein` | Native `Protein` |
| `DNA`, `RNA` | `dna`, `rna` | Corresponding nucleic acid |
| `NON_POLYMER` | `ligand` | One molecule per chain |
| `BRANCHED` | `branched` | Ordered CCD residues with explicit links |
| `WATER` | `water` | Drop HOH or DOD and record the key, or reject with `drop_water=False` |

Unsupported types, mixed chains, blank keys, duplicate atoms and conflicting
declarations fail. `is_polymer` alone cannot establish a chain kind.

### Sequence and modification positions

Pass `chain_info` from the parser. The preferred sequence is
`processed_entity_canonical_sequence`. If absent, the adapter translates
the full `res_name` table. For unresolved positions supply unique `res_id`
values that align that table to the observed residues. For example, atoms
at 1 and 3 with records ALA, MET, GLY at 1–3 produce `AMG` and a missing
source label at position 2. Atom-only conversion gives `AG`.

Modified residues keep CCD codes at one-based native positions. An ambiguous
sequence, misaligned table or inconsistent observed name fails. Insertion
codes are part of source labels. No coordinates are fabricated for dynamics.

## Ligands and bonds

[CCD validation](../src/bioemu2_atomworks/data/ligands.py) runs while the
original atom names, elements and bonds are available (D-004).

| Declaration | What is checked |
|---|---|
| Matching CCD code | Exact heavy atom names and elements. If supplied, internal heavy atom connections must match regardless of bond order. |
| Generic `UNK`, `UNL`, `UNX` or `LIG` | Requires `ligands={key: bioemu2.Ligand(...)}` with that same source key. |
| Renamed CCD, SMILES or InChI | Heavy atom counts by element. The caller owns identity and stereochemistry. Explicit links require a known atom mapping. |
| Branched chain | CCD checks on every residue in every copy, plus a connected graph of explicit links between residues. |

BioEmu2 templates provide internal and standard backbone bonds. Other
[explicit bonds](../src/bioemu2_atomworks/data/bonds.py) must be single,
with mapped endpoints. A bond to a dropped water fails. Without a BondList
the adapter has no evidence for extra connections.

A single missing heavy leaving atom is allowed when the CCD marks it and
its neighbor on that residue has the explicit link. For a linked ligand such
as DHS in 1QFE, the adapter uses a native one-residue `Branched` template
and retains the ligand kind in the identity map. Copies merged into one
native entity must agree on which residues lose leaving atoms.

## MSA and contacts

`msa=None` constructs a local query for each protein. Supply raw unpaired
A3M text per protein key or a native `MSA` for paired rows. The
[binding checks](../src/bioemu2_atomworks/data/msa.py) require exactly the
protein keys, matching query sequences and alignment widths. Paired rows
require a heteromer and equal row counts. Contact tokens use source chain
keys and one-based native positions. BioEmu2 validates the remapped contacts.

## Returning coordinates

[Trajectory conversion](../src/bioemu2_atomworks/data/trajectory.py) keeps
native atom order and converts nm to Å. `chain_id` recovers the source ID,
`native_asym_id` records its native counterpart and `res_id` is the native
position. Read `source_res_id` and `source_ins_code` where `has_source_residue`
is true. Explicit single bonds keep their declaration order. Other unknown
bond orders use `BondType.ANY`. Original B factors, occupancies and atom
serials are lost.

For dynamics, every native atom must appear exactly once with finite
coordinates. The adapter accepts a permutation and restores native order.
Supplied bonds must match the topology. The [round-trip tests](../tests/test_trajectory.py)
check permuted frames, missing atoms, bonds and the independent Fc example.
