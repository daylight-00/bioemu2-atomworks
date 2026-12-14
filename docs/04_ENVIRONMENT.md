# 04 — Environment

## Installing

Run from the adapter repository root. Use a fresh Linux environment with
Python 3.12 or newer. Choose the row for your task.

| Task | Install | CLI |
|---|---|---|
| Conversion, CPU parity | `python -m pip install -e '.[native]'` | `bioemu2-atomworks` |
| Preview inference on an NVIDIA GPU | `python -m pip install -e '.[preview]'` | `bioemu2-atomworks` |
| Reproduce source checks against a sibling checkout | [Locked environment](../reproducibility/README.md) | `python -m bioemu2_atomworks.cli` |

The base package leaves BioEmu2 to the environment. The `native` extra
installs it. The `preview` extra selects `bioemu2[cuda]` because the preview
configuration uses cuEquivariance operators. The pinned
[BioEmu2 requirements](https://github.com/microsoft/bioemu2/blob/8d4a2b7238716a94543ceaf411dfe32f99c1ae7c/README.md#system-requirements)
specify Linux and an NVIDIA GPU for inference.
Weights are separate. The example files live in the repository. Run the
examples from its root, including when testing a wheel. In an activated
uv environment, `uv pip install` can replace `python -m pip install`.

## Verified against

| Runtime | BioEmu2 | Torch | NumPy | cuEquivariance |
|---|---|---|---|---|
| Package environment with `preview` | 0.1.0rc0 | 2.13 | 2.4.6 | 0.11.1 |
| Reference environment, Python 3.14 | [`8d4a2b7`](../reproducibility/UPSTREAM.lock) | 2.15 | 2.5.5 | 0.14.0 |

The reference uses AtomWorks 3.1.2 and Biotite 2.0.0. Its Torch and NumPy
versions exceed the bounds declared by the BioEmu2 package. Keep it in a
separate environment. Installing the package extras there can replace the
versions under test. See [upstream checks](../reproducibility/README.md#upstream-checks)
for the known kernel test exceptions.

## Checkpoint selection

BioEmu2 loads a local `checkpoint.ckpt` with `config.yaml` in the same
directory. Keep the snapshot paths together. Resolving a single symlink
to a cache blob can lose its neighboring configuration. The pinned
[preview revision and both SHA-256 digests](../reproducibility/UPSTREAM.lock)
identify the pair used for verification.

- **CLI** — pass `--checkpoint-path "$BE2_CHECKPOINT"` to `sample`.
- **Wrapper** — pass `checkpoint_path=` to `AtomWorksBioEmu2`.
- **Engine** — pass `ckpt_path=` when the engine owns the model.

`BE2_CHECKPOINT` is a convenience for the reference environment and tests.
The CLI reads the explicit flag. Omitting the path delegates checkpoint
selection to BioEmu2, which may access its model repository. See
[local snapshot verification](../reproducibility/README.md#checking-the-preview).

Use `--device cuda` for preview sampling. The pinned native GPU default
uses mixed BF16. For explicit FP32 use the
[wrapper example](03_MODEL.md#model-and-session). A seed alone does not
guarantee repeatable GPU results. See the
[deterministic comparison](02_PARITY.md#output-parity).

### CPU limits

CPU conversion and P0–P4 comparison require no weights. The CLI can
also select CPU in the absence of CUDA, using `32-true` and
`matmul_precision=None`. The small GYD system passed CPU model tests
with those settings. Larger inputs can invoke GPU-only kernels. For example,
6LYZ passes CPU parity, but preview sampling invokes a Triton kernel that
requires an active GPU driver. Use an NVIDIA GPU for the sampling example.

## Checks

`doctor` reports the imported package path, source commit and changes under
`src` when available, or the installed BioEmu2 version. It checks the
polymer template asset, reports runtime versions and CUDA availability,
and loads no checkpoint. Compare the actual commit to `locked_commit`
yourself. The latter can be null outside a source checkout. The lock
records the intended revision and does not switch Git branches.

For a weight-free check use [the parity command](../README.md#quickstart).
For CPU and GPU test commands see [running the checks](../reproducibility/README.md#running-the-checks).

## Environment variables

| Name | Effect |
|---|---|
| `BE2_CHECKPOINT` | Local preview file used by tests and the GPU script. An empty value skips preview tests in ordinary pytest runs. |
| `BIOEMU2_ROOT`, `DESIGN_ROOT`, `BE2_VENV` | Override the native checkout, common parent or virtual environment in `env.sh`. |
| `BE2_TEST_CONFIG` | Path to upstream `tests/assets/tiny_config.yaml` for tiny-model tests without a checkout. |
| `HF_HUB_CACHE`, `HF_HOME` | Hugging Face snapshot locations used by the activation script. |
| `BIOEMU2_CCD_CACHE`, `BIOEMU2_TEMPLATE_CACHE` | Native CCD files and generated templates. Tests use the committed subset and a temporary template directory. |
| `BIOEMU2_EMBEDS_CACHE` | Optional native embedding cache directory. Unset during independent measurements. |
| `CUBLAS_WORKSPACE_CONFIG` | Set to `:4096:8` before starting deterministic CUDA verification. |
