# 00 — Scope and decisions

## What this project is

> Given equivalent declarations, an AtomWorks structure must produce the
> same BioEmu2 features and ordered topology as a native input. Under
> repeatable execution the two paths must also return the same coordinates.

```text
AtomArray + chain_info ── F ──► System, MSA, contacts ──► native preparation
native trajectory      ── G ──► AtomArray or AtomArrayStack
starting frames        ── H ──► native trajectory in System atom order
```

[F](../src/bioemu2_atomworks/data/atomworks_to_system.py) constructs a
declaration. [G and H](../src/bioemu2_atomworks/data/trajectory.py) move
coordinates across the interface. This distinction matters when an input
structure has an unresolved loop. Its sequence can define a complete system,
while its observed coordinates alone cannot initialize that system's dynamics.

## Who owns each step

| Owner | Responsibility | How to isolate a failure |
|---|---|---|
| AtomWorks | Decode the file and resolve the requested connections under its parsing policies. | Call `parse` directly with the same explicit `ParseConfig`. Inspect the asymmetric unit. |
| Adapter | Choose and record file defaults, validate representability, map identifiers and units, and forward the requested settings. | Compare the declaration, conditioning and returned atoms against an independent reference. |
| BioEmu2 | Construct templates, features and topology from the declaration, run inference and assess physical quality. | Start from a native `System` without the adapter. Hold the runtime and inputs fixed. |

Report a discrepancy at the earliest step that reproduces it. If native
code cannot represent the input, reject it at conversion and explain why.
Track temporary workarounds and their removal criteria in the
[compatibility notes](05_ROADMAP.md#limits-at-the-upstream-boundary).

## Decisions

### D-001 — Convert at the System boundary

BioEmu2 has separate preparation paths for the embedding network and the
sampler. Both take a `System`. The adapter supplies it once, together with
the MSA and contacts for conditioning. BioEmu2 owns tokenization, batching,
templates, topology and sampling. This makes both paths independently
[testable on CPU](02_PARITY.md#input-parity).

### D-002 — Preserve chain identity

A chain label can refer to multiple assembly copies. Require a consistent
chain kind and one key per copy. Keep a mapping from source keys to native
IDs because BioEmu2 can group equivalent entities and reorder chains.
Use it for MSAs, contacts, bonds and the [return path](01_ADAPTER.md#returning-coordinates).
Record waters removed by the adapter.

### D-003 — Keep unresolved residues

Read the full polymer sequence and aligned modification records when
available. Preserve gaps in the map to source residues. Reject ambiguous
positions. With atoms alone, record that the sequence came from observed
residues. [Adapter tests](../tests/test_adapter.py) exercise both cases.

### D-004 — Check ligand declarations before conversion

A native template can hide errors in an input structure. Compare named CCD
components and each branched residue with the dictionary before sampling.
Keep the narrower composition check for renamed or string-defined molecules.
[Bond policy](01_ADAPTER.md#ligands-and-bonds) covers explicit links,
leaving atoms and the limits of these checks.

### D-005 — Keep conditioning consistent

The default is `equilibrium` with a local query-only MSA. A pipeline binds
its mode when it prepares features. Sessions, the engine and parity inherit
that mode and reject conflicts. Direct `adapt` results remain reusable across
modes. [Mode resolution](../src/bioemu2_atomworks/mode.py) is shared.

### D-006 — Preserve the meaning of coordinates

Convert between MDTraj nm and Biotite Å once per crossing. Validate complete
starting frames against the native atom identities and supplied connectivity.
An ensemble, a set of endpoints and an ordered path answer different questions.
The [result kind](03_MODEL.md#reading-a-result) distinguishes them even when
the arrays have the same shape.

### D-007 — Limit compatibility code to upstream gaps

Use native loading, sessions and caching. Isolate private model access in
[model/_compat.py](../src/bioemu2_atomworks/model/_compat.py). Check explicit
embedding reuse against the model, runtime and conditioning. Retire these
accesses when the native interfaces cover them. The
[session tests](../tests/test_model.py) exercise changes to that contract.

### D-008 — Verify the conversion independently

Compare declarations, features and topology against frozen references at
[all five levels](02_PARITY.md). Test malformed input separately. Establish
native repeatability before comparing outputs under the same settings.
Report BioEmu2's physical quality assessment alongside coordinate equality.

## Scope limits

The core provides conversion, inference and verification without a training
framework. Remote MSA searches, chemical repair, training objectives and
changes to the native model are outside its scope. See [known limitations](05_ROADMAP.md).
