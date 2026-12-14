# 05 — Compatibility and limits

## Limits at the upstream boundary

The [isolation checks](../reproducibility/RESULTS.md#upstream-isolation-checks)
reproduce two behaviors directly in the upstream libraries.

| Component | Observed behavior | Adapter behavior |
|---|---|---|
| AtomWorks | Numeric BinaryCIF connection IDs can prevent disulfide matching. See [AtomWorks PR #136](https://github.com/RosettaCommons/atomworks/pull/136). | [Normalize IDs](../src/bioemu2_atomworks/data/loading.py) before parsing. The default requests `covale` and `disulf`. Explicit parser settings take precedence. |
| BioEmu2 | Linking one copy of a merged branched entity can remove a leaving atom from every copy. | [Reject copies](../src/bioemu2_atomworks/data/ligands.py) that require different leaving atoms at the same position. |

The [session wrapper](../src/bioemu2_atomworks/model/_compat.py) reads
precision settings and cached embeddings through private BioEmu2 interfaces.
Those accesses depend on the [tested versions](04_ENVIRONMENT.md#verified-against).

## Inference limits

- [CPU parity](04_ENVIRONMENT.md#cpu-limits) covers input preparation and topology.
  Preview sampling requires a supported NVIDIA GPU.
- The adapter preserves every frame. A [coordinate match](02_PARITY.md#output-parity)
  can include frames that fail BioEmu2's physical quality checks.

## Rechecking compatibility

| Change | Checks |
|---|---|
| BioEmu2 revision or checkpoint | P0–P4, deterministic native repeats, session reuse, propagation and independent rollout |
| AtomWorks or Biotite version | Parser defaults, modified residues, malformed glycans and the four-link and zero-link 6LYZ controls with and without ID normalization |
| Runtime or device | Repeatability and output parity at the same precision, input policy and sampler settings |
