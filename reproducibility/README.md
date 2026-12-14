# The reference environment

Use this directory to reproduce the [parity record](../docs/02_PARITY.md)
on Linux x86-64. For ordinary package use, see the
[installation guide](../docs/04_ENVIRONMENT.md#installing).

## Rebuilding it

Start in the adapter root with Bash and a sibling `../bioemu2` checkout at
the commit in [UPSTREAM.lock](UPSTREAM.lock). Run each command from the
adapter root unless indicated otherwise.

```bash
git -C ../bioemu2 rev-parse HEAD
uv sync --project reproducibility --locked
source reproducibility/env.sh
python -m bioemu2_atomworks.cli doctor
```

[`uv.lock`](uv.lock) pins the Python packages. [`env.sh`](env.sh) puts both
source trees on `PYTHONPATH`. Check the imported path and commit in the
doctor output. The lock file records the expected source revision. Neither
activation nor `uv sync` checks out that revision for you.

Set `BIOEMU2_ROOT` to use a different native checkout or `DESIGN_ROOT` to
change the common parent. Activation selects `BE2_VENV` when set, then
`reproducibility/.venv`, then the common parent's `.venv`. To reuse an
existing environment, set `BE2_VENV` to its directory before activation.

For CPU parity without the preview, add `--no-group cuda` to the sync
command and set `export BE2_CHECKPOINT=""` before activation. This is the
weight-free path used by [CI](../.github/workflows/ci.yml). Keep the CUDA
group for the preview even on CPU.

## Checking the preview

[UPSTREAM.lock](UPSTREAM.lock) also pins the model snapshot, directory
and SHA-256 hashes of the weights and configuration. When `BE2_CHECKPOINT`
is unset, activation looks for both files in the local Hugging Face cache.
It performs no download. Alternatively export the checkpoint file path
before activation. Verify the locked pair with

```bash
python - <<'PY'
import configparser
import hashlib
import os
from pathlib import Path

lock = configparser.ConfigParser()
lock.read("reproducibility/UPSTREAM.lock")
checkpoint = Path(os.environ["BE2_CHECKPOINT"])
for name, path in (("checkpoint.ckpt", checkpoint),
                   ("config.yaml", checkpoint.with_name("config.yaml"))):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != lock["bioemu2-preview"][name + ".sha256"]:
        raise SystemExit(f"Digest mismatch for {path}")
    print(name, actual)
PY
```

## Running the checks

The default suite runs on CPU and uses the committed CCD subset.
It includes the preview test when `BE2_CHECKPOINT` points to a local file.

```bash
export BIOEMU2_CCD_CACHE="$PWD/tests/data/ccd"
python -m bioemu2_atomworks.cli parity tests/data/6lyz.bcif tests/data/gold/6lyz.yaml
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
```

To check the [shared inference calls](../docs/03_MODEL.md#inference-engine)
and [optional trainer](../docs/03_MODEL.md#optional-foundry-trainer), make
[Foundry 0.x](https://github.com/RosettaCommons/foundry/tree/e9b7f0f763a792583631a6f1d83906964cda4ae7)
and its dependencies importable, then run
`PYTHONPATH="../foundry/src:$PYTHONPATH" python -m pytest -q -k foundry`.
The tests skip when Foundry is absent. The packaged `foundry` extra uses
`rc-foundry` 0.2.0 on Python 3.12. Foundry 1.0 removed the shared trainer.

For deterministic GPU checks, select a supported NVIDIA device. The
measurement script verifies both preview files and the BioEmu2 source
revision. The full run includes 6LYZ sampling, propagation and rollout,
plus 2HHB equilibrium sampling. The BF16 run requires native BF16 support.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset BIOEMU2_EMBEDS_CACHE
python -m pytest -q -m gpu tests/test_model.py
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p runs
python scripts/measure_output_parity.py 32-true --full --json runs/fp32.json
python scripts/measure_output_parity.py bf16-mixed --full --json runs/bf16.json
python scripts/measure_output_parity.py 32-true --extended --json runs/extended-fp32.json
python scripts/measure_output_parity.py bf16-mixed --extended --json runs/extended-bf16.json
```

The allocator setting reduced fragmentation for 2HHB on a 12 GB GPU.
Use `--extended` for the four other deposited structures, paired MSA with a
contact and nucleic acids. Omit both flags for the 6LYZ sample and endpoint.
The JSON includes the device, versions, input policy and a SHA-256 digest
of each coordinate array in Å. Digest comparisons apply within one runtime.

On Slurm, [the batch script](../scripts/parity_gpu.sbatch) runs the GPU test
on the allocated device. Pass a precision to include the 6LYZ measurement,
for example `sbatch scripts/parity_gpu.sbatch 32-true`.

See [verification results](RESULTS.md) for the native repeats, coordinate
comparisons and physical quality checks.

## Upstream checks

The following historical checks used BioEmu2 `8d4a2b7`.

CPython 3.14.5, Torch 2.15.0 (CUDA 13.2), NumPy 2.5.5, AtomWorks 3.1.2,
Biotite 2.0.0, cuEquivariance 0.14.0 and Triton 3.9.0 on an RTX 4070 Ti.
The lock records a development configuration outside BioEmu2's declared
Torch and NumPy ranges.

- Both import orders produced matching AtomWorks annotations, coordinates
  and bonds on 6LYZ. The selected upstream CPU tests passed, including
  feature preparation, atom ordering and a locally generated tiny checkpoint.
- The three upstream test files below yielded 48 passes, 5 failures and
  4 expected skips. The `cueq or triton` subset had 34 passes and the 4 skips.
- With `MKL_CBWR=AVX` for that command only, all four CPU padding failures
  cleared. One GPU failure remained in `test_backward[vanilla-bf16]` for
  outer product mean. One of 1,420,800 gradient elements exceeded tolerance
  (absolute error 0.004202, limit 0.004). The script leaves MKL settings alone.

```bash
cd "${BIOEMU2_ROOT:-../bioemu2}"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -ra \
  tests/biomoa/ops/test_{triangle_multiplication,outer_product_mean}.py \
  tests/biomoa/modules/test_pairmixer.py
```
