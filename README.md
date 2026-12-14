# bioemu2-atomworks

**BioEmu2 on AtomWorks structures, with native features, topology and
sampling semantics preserved.**

The adapter translates an AtomWorks structure into BioEmu2's own declarations.
BioEmu2 builds the features and topology, runs the model and samples coordinates.
The adapter returns Biotite arrays with the source chain and residue identities.

```text
AtomArray + chain_info ── adapt ──► System + MSA + contacts ──► BioEmu2
                                           │                      │
                              exact CPU parity, P0–P4       MDTraj (nm)
                                                                  │
AtomArray or AtomArrayStack (Å) ◄───────── identity map ────────────┘
```

## Status

| Part | Verified behavior |
|---|---|
| [Adapter and reverse conversion](docs/01_ADAPTER.md) | Six deposited structures, including modified residues, metal, heme, covalent ligands and branched glycans. Round trips preserve native atom order and declared links. |
| [Input parity](docs/02_PARITY.md) | All five levels match independent native references exactly in both `equilibrium` and `structure` mode. CPU only, no weights required. |
| [Inference](docs/03_MODEL.md) | The wrapper, engine and CLI use the native model. Deterministic tests cover sampling, propagation and rollout. |
| [Optional Foundry trainer](docs/03_MODEL.md#optional-foundry-trainer) | Tests cover atom labels, gradients and checkpoint restoration with a caller-supplied loss. |

The adapter preserves native outputs, including frames that fail BioEmu2's
physical quality checks. See [what parity establishes](docs/02_PARITY.md#output-parity)
and [known limitations](docs/05_ROADMAP.md).

## Quickstart

From the repository root, use a Linux environment with Python 3.12 or newer.
The `native` extra installs BioEmu2 for conversion and CPU parity.

```bash
python -m pip install -e '.[native]'
bioemu2-atomworks doctor
bioemu2-atomworks parity tests/data/6lyz.bcif tests/data/gold/6lyz.yaml
```

The parity command compares the file with an independently authored native
System. It prints the parsing settings and the number of fields checked at
each level. A mismatch or an empty level fails the command.

```python
from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.data.loading import parse_structure

atoms, chain_info = parse_structure("tests/data/6lyz.bcif")
prepared = adapt(atoms, chain_info=chain_info)
assert prepared.system.chain_ids == ["A"]
assert len(prepared.system.bonds) == 4
```

## Checkpoints and sampling

Run preview sampling on a Linux host with a supported NVIDIA GPU. Install
the `preview` extra in place of `native`.
Set `BE2_CHECKPOINT` to the local checkpoint beside its `config.yaml`.
The [environment guide](docs/04_ENVIRONMENT.md#checkpoint-selection)
covers the pinned snapshot and GPU precision.

```bash
python -m pip install -e '.[preview]'
bioemu2-atomworks sample tests/data/6lyz.bcif --device cuda \
  --checkpoint-path "${BE2_CHECKPOINT:?Set the local checkpoint path}" \
  --out-dir runs/6lyz --seed 12
```

The result is `runs/6lyz/0.npz`. Choose a fresh output directory for another
run. The default `equilibrium` mode draws independent samples with a query-only
MSA. Use `--mode structure` for structure prediction. The [session API](docs/03_MODEL.md)
takes starting coordinates for dynamics and distinguishes endpoints from paths.

## What the adapter refuses

- A chain with conflicting kinds, ambiguous assembly copies or a modification
  that cannot be aligned to its sequence. Pass `chain_info` to keep unresolved
  residues. Atoms alone describe only observed positions.
- A generic ligand label such as `LIG` without an explicit declaration,
  mismatched CCD heavy atoms or inconsistent internal bonds in a glycan.
- A chain declaration, MSA query or contact that fails to bind to its target.
- A mode that conflicts with prepared features, or a starting frame with
  missing atoms, duplicate identities or incompatible connectivity.

The [design decisions](docs/00_SCOPE.md) explain why these checks belong at
the boundary. [Conversion rules](docs/01_ADAPTER.md) cover input policies,
including water removal and explicit disulfides.

## Layout

```text
src/bioemu2_atomworks/
  data/                 file loading, conversion, identity, MSA, trajectory, pipeline
  model/                native model wrapper, sessions, compatibility checks
  inference/            resident engine and result archives
  training/             batch collation and optional Foundry trainer
  parity/               exact comparison of native inputs and topology
  cli.py  doctor.py  mode.py  paths.py
tests/                  CPU tests by default, GPU checks by request
  data/                 structures, frozen System YAMLs and offline CCD records
scripts/                GPU verification and output measurements
reproducibility/        pinned environment, checkpoint hashes and verification results
docs/                   design record, starting at docs/README.md
```

## Environments

Use the [installation guide](docs/04_ENVIRONMENT.md) for the packaged runtime.
For a sibling BioEmu2 source checkout, follow the
[reference environment](reproducibility/README.md). It has a separate lock
and uses `python -m bioemu2_atomworks.cli`. The [design record](docs/README.md)
links each contract to its implementation and tests.

## License

[MIT](LICENSE). BioEmu2, its checkpoints and the other dependencies are
distributed separately under their respective terms.
