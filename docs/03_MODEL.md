# 03 — The model, pipeline and engine

| Task | Entry point | Needs weights |
|---|---|---|
| Inspect a native declaration | [`adapt`](01_ADAPTER.md) | No |
| Inspect native features and topology on CPU | [`build_bioemu2_pipeline`](#pipeline) | No |
| Sample, propagate or roll out from the same system | [`AtomWorksBioEmu2.create_session`](#model-and-session) | Yes |
| Sample a collection of inputs and save archives | [`BioEmu2InferenceEngine.run`](#inference-engine) | Yes |

## Pipeline

The [AtomWorks transform](../src/bioemu2_atomworks/data/pipelines.py) runs
after any `pre_transforms`. It reads `atom_array` and optional `chain_info`,
`msa`, `contacts`, `ligands` and `chain_kinds`. Declare each option in one
place. Supplying it both on the pipeline and in a record raises an error.

```python
from bioemu2_atomworks.data.loading import parse_structure
from bioemu2_atomworks.data.pipelines import build_bioemu2_pipeline

atoms, chain_info = parse_structure("tests/data/6lyz.bcif")
pipeline = build_bioemu2_pipeline(mode="structure")
record = pipeline({"atom_array": atoms, "chain_info": chain_info})
assert record["bioemu2"].mode == "structure"
assert record["embedding_input"].num_nodes == record["topology"].n_atoms
assert record["sampling_batch"].atom_pad_mask.device.type == "cpu"
```

`record["bioemu2"]` is an `AdaptedInput` bound to `structure`. Passing it
to `create_session` inherits that mode. An explicit conflicting mode fails
(D-005). The other fields expose BioEmu2's preparation steps for inspection.
For ordinary inference, passing the atoms directly avoids preparing features
twice.

## Model and session

[`AtomWorksBioEmu2`](../src/bioemu2_atomworks/model/bioemu2.py) owns a
native model. Supply a loaded native model via `model=` or pass options
to `bioemu2.load_model`. Each session holds one `EmuSession` and a fixed
conditioning context. The following example uses the [local preview](04_ENVIRONMENT.md#checkpoint-selection)
and a CUDA device in FP32.

```python
import os

from bioemu2_atomworks.data.loading import parse_structure
from bioemu2_atomworks.model.bioemu2 import AtomWorksBioEmu2

atoms, chain_info = parse_structure("tests/data/6lyz.bcif")
owner = AtomWorksBioEmu2(
    checkpoint_path=os.environ["BE2_CHECKPOINT"],
    device="cuda",
    precision="32-true",
    matmul_precision=None,
)
session = owner.create_session(atoms, chain_info=chain_info)
samples = session.sample(num_samples=1, seed=12)
endpoints = session.propagate(samples, lag_time_ns=1.0, seed=7)
paths = session.rollout(samples, lag_time_ns=1.0, num_trajectory_steps=2, seed=7)
assert paths.metadata["time_ps"] == [[0.0, 1000.0, 2000.0]]
```

The example checks frame order and time units. A returned path can include
frames that fail [physical quality checks](02_PARITY.md#output-parity).

`sample` draws from the conditioned system. Input coordinates enter
`propagate` and `rollout` through the starting frames. Both require
`equilibrium` mode. They accept a compatible sample result, a complete
`AtomArray` or a stack. To continue one path, select its final frame,
for example `paths.atoms[0][-1]`. See [frame validation](01_ADAPTER.md#returning-coordinates).

## Reading a result

Use `result.kind` to interpret `result.atoms` (D-006). Coordinates are in Å.
The API takes lag time in ns. The time axis in the archive is in ps.

| Kind | Shape and meaning |
|---|---|
| `structure` | One `AtomArray` for one prediction, otherwise a stack |
| `ensemble` | Stack of independent equilibrium samples, even for one sample |
| `propagation` | Stack of endpoints in starting-frame order |
| `trajectory` | List of stacks, one per starting frame, each including time zero |

## Inference engine

The [engine](../src/bioemu2_atomworks/inference/engine.py) accepts a checkpoint
via `ckpt_path=` or an existing **wrapper** via `model=owner`. It initializes
once and releases only a model it loaded itself on context exit. `run`,
`forward` and calling the engine directly perform the same sampling operation.

The optional [Foundry test](../tests/test_model.py) checks shared signatures
and calls [`BaseInferenceEngine.forward` and `__call__`](https://github.com/RosettaCommons/foundry/blob/e9b7f0f763a792583631a6f1d83906964cda4ae7/src/foundry/inference_engines/base.py#L236-L240)
with this engine. The adapter loads a native BioEmu2 checkpoint and returns
`list[Result]`. Use `result.metadata["example_id"]` to recover each input ID.

Inputs can be paths, arrays, `(atoms, chain_info)` pairs, prepared inputs,
sequences or ID-keyed mappings. Named records accept
`{id: {"atom_array": atoms, ...}}` with per-example options. Common conversion
options go in `adapter_options`. Duplicate declarations fail. File paths
accept [parser options](01_ADAPTER.md#file-inputs).

Results follow input order. With `out_dir`, the engine checks all IDs and
existing paths before sampling. A sequence uses zero-based IDs. Each NPZ
is published separately using a hard link after the write succeeds.
All paths in a trajectory archive must share annotations and bonds.
To inspect the
[quickstart sample](../README.md#checkpoints-and-sampling) in a new process, run

```python
from bioemu2_atomworks.inference.engine import load_result

result = load_result("runs/6lyz/0.npz")
print(result.kind, result.metadata["inputs"]["mode"])
print(result.metadata["atomworks.parse_config"])
```

## What is recorded

| Metadata | Contents |
|---|---|
| `inputs` | Model fingerprint, upstream revision or version, mode, precision, recycle count and digests for system, MSA, contacts and topology |
| `identity`, `msa_source` | Source chain and residue correspondence, dropped waters, declared bonds and query or caller MSA |
| `source`, `load_options`, `torch`, `device`, `deterministic` | Imported BioEmu2, requested loading options and runtime |
| `sampler` and call settings | Sampler type, scalar dataclass settings, seed, batch size and operation arguments |
| `initial_frames`, `x0_sha256`, `time_ps` | Starting-frame count and digest for dynamics, times for rollout |
| `example_id`, `atomworks.version`, `atomworks.parse_config` | Engine ID and, for engine-parsed files, the parser version and settings |

When writing NPZ files, `save_result` replaces local paths for the BioEmu2
source, checkpoint, caches, CCD mirror and manual embeddings with `<local>`.
The in-memory result keeps those paths. Model fingerprints and input digests
remain in the archive. Review example IDs and custom metadata before sharing.

Keep the original declarations, alignments and custom sampler configuration.
Digests identify inputs but cannot reconstruct them. Caller-supplied arrays
carry no automatic record of an earlier parse.

## Embedding reuse

`BIOEMU2_EMBEDS_CACHE` enables native disk caching. For explicit reuse,
pair `session.save_embeddings(directory)` with
`create_session(..., embeddings_dir=directory)`. The latter checks the
manifest against the context and the SHA-256 of `embeddings.pt`. Use
trusted files, a fingerprinted model and a clean source checkout or
versioned installation.

Before each operation the session checks the model object, fingerprint,
conditioning, precision and recycle count. Create a new session for changed
settings. After changing weights, use a fresh owner and fingerprint.
In-place parameter changes are invisible to these checks. Precision reads
and the cached embeddings used for rollout are isolated in
[`_compat.py`](../src/bioemu2_atomworks/model/_compat.py) (D-007).

## Optional Foundry trainer

`bioemu2_atomworks.training.BioEmu2Trainer` extends Foundry 0.x
`FabricTrainer`. Only importing the trainer requires Foundry. See
[source setup and checks](../reproducibility/README.md#running-the-checks).

1. Set `attach_labels=True` on `build_bioemu2_pipeline`. The pipeline matches
   source chain, residue number, insertion code, residue name, atom name and
   element to native atom order. `labels["atom_coords"]` holds coordinates
   in Å. Select `labels["atom_mask"]` before arithmetic. Unmatched, unresolved,
   nonfinite and zero-occupancy atoms have NaN targets.
2. Add finite `noisy_coords` of shape `(N, 3)` in the same order and a
   positive scalar `sigma` to each record. For time conditioning in
   equilibrium mode, also supply `coords_cond` in Å and `lag_time_ns`.
   Use `collate_fn=collate_training` from the training module. The collator
   converts lags to ps and masks padding separately from missing observations.
3. Set `train_cfg.model.net._target_` to
   `bioemu2_atomworks.training.load_score_model` with a trusted
   `checkpoint_path` and adjacent `config.yaml`. This initializes a separate
   model from native EMA weights. Resume optimizer and scheduler state from
   a trusted Foundry checkpoint.
4. Pass `loss(output, batch)` as `loss=` or override `compute_loss`.
   It receives the native score-model output and the collated dictionary
   (`batch`, `sigmas`, `labels`, `example_id`). Return a finite scalar tensor.
   The caller chooses the objective and input corruption policy.
5. After restoring a trusted Foundry checkpoint, call
   `export_score_model(trainer.state["model"].state_dict(), config_path=config, output_dir=dest)`
   from the training module with the original native `config.yaml` and a new
   directory. Pass the returned path to `AtomWorksBioEmu2(checkpoint_path=...)`.
   The export stores current weights in the native EMA container without
   averaging. A digest of the weights and the native config identifies the
   embedding cache. Keep the Foundry checkpoint for resuming training.

The [CPU lifecycle test](../tests/test_training.py) uses a masked probe on a
small model to check backward, validation, resume and native reload. It
measures no training quality.
