# 02 — Parity method and results

## Result

On the [reference runtime](../reproducibility/README.md), all six file
inputs matched independently specified BioEmu2 systems at P0–P4 in both
modes. Output comparisons also matched under deterministic execution.
A sample can match exactly and still fail BioEmu2's physical quality checks.

## Input parity

[`compare_inputs`](../src/bioemu2_atomworks/parity/run.py) prepares the
reference and the adapted declaration separately through native BioEmu2
functions. Both receive the same mode. All five levels run on CPU without
a checkpoint (D-001, D-008).

| Level | Compared on both paths | What a mismatch can reveal |
|---|---|---|
| P0 | Serialized `System`, unpaired and paired MSAs, contacts | A lost modification, explicit link or chain assignment |
| P1 | `prepare_structure` embedding features | Different query, alignment rows or conditioning |
| P2 | `batch_collate` output | Changes to batched representation |
| P3 | `prepare_sampling_inputs` sampling batch | Different template or bond features |
| P4 | Ordered chains, residues, atoms and normalized bonds | Changed atom identity, order or connectivity |

The [comparator](../src/bioemu2_atomworks/parity/compare.py) checks field
presence, types, shapes, dtypes and exact values. Each level must compare
at least one field. Counts depend on the molecule and upstream version.
For example, 6LYZ with four disulfides checked 37 / 1,030 / 38 / 30 / 8,484 fields.
In a [negative control](../tests/test_parity.py), adding an alignment row
changes P1 while leaving P3 and P4 unchanged.

## What serves as the reference

[Fixture records](../tests/data/README.md) document the sources of the
[System YAMLs](../tests/data/gold). The references were built independently
of adapter output. Native and adapted inputs deliberately share the same
BioEmu2 implementation. The CLI uses a query-only MSA and refuses references
with contacts. For paired rows or contacts use `compare_inputs` with an
independent `reference_msa` and `reference_contacts`.

| Fixture | Boundary exercised |
|---|---|
| 6LYZ | BinaryCIF numeric residue IDs and four disulfides |
| 1A8O | Four MSE modifications and one disulfide |
| 4Q8N | Zinc and one disulfide |
| 2HHB | Multiple chains, heme and native entity ordering |
| 1QFE | Two covalent protein–ligand links and leaving atoms |
| 1H3X | Two branched glycans, four disulfides and 16 other links |

[Round-trip tests](../tests/test_trajectory.py) also cover the native Fc
example. Its FUC residues and six disulfides differ from deposited 1H3X
(FUL and four). It has its own reference. Two-frame tests permute atoms
and check returned coordinates within 5 × 10⁻⁷ nm after float32 unit
conversion. That tolerance applies only to the return trip.

## Output parity

The [model tests](../tests/test_model.py) enable deterministic algorithms.
Two fresh native runs must agree on coordinates and times before comparison
with the adapter. Each comparison fixes model, conditioning, sampler, seed,
batching, precision and starting coordinates as applicable. The equality
test compares `native.xyz * 10` to Biotite coordinates in Å.

- **GYD** uses two samples and two EDM steps in each mode. Equilibrium
  checks include one endpoint per starting frame and paths at 0, 1 and 2 ns.
  The independent rollout reference calls `model.embed` and
  `simulate_trajectory_with_embeddings` directly.
- **Assembly copies** exercise native entity merging and propagation from
  permuted atoms with distinct source copy IDs.
- **6LYZ** retains all four deposited disulfides. The 200-step comparison
  covers equilibrium and structure sampling, a 1 ns endpoint and a two-step
  rollout. Both paths start dynamics from the same coordinates after a
  float32 round trip through Å. The native rollout computes fresh embeddings
  from the YAML system. The adapter reuses its sampling session.
- **2HHB** exercises equilibrium sampling with four protein chains and four
  hemes. The comparison includes every atom in native order.
- **Extended equilibrium checks** cover a two-chain paired MSA with one
  contact, 1QFE, 1H3X, 1A8O, 4Q8N and separate DNA and RNA inputs.

The [measurement script](../scripts/measure_output_parity.py) checks both
paths against their own systems with BioEmu2's `high_quality` filter.
Pass flags and first failure reasons must agree for every frame. BioEmu2
checks protein geometry only. For DNA and RNA alone, `high_quality` is
`null`. See the [GPU records](../reproducibility/RESULTS.md#gpu-output-parity).

## Limits and reproduction

These checks test the translation and calls into a fixed native runtime.
They cannot establish sample quality, a rejection rate from one frame,
agreement across devices or compatibility with other upstream revisions.
A successful measurement means the checked paths agree, even if the
physicality report rejects the frames.

See [how to run the checks](../reproducibility/README.md#running-the-checks)
and the [verification results](../reproducibility/RESULTS.md) for reference
inputs, controls and measurements.
