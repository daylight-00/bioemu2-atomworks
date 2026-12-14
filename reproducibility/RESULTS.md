# Verification results

These results use the [pinned source and preview](UPSTREAM.lock).
See [test commands](README.md#running-the-checks) and the
[comparison method](../docs/02_PARITY.md). Each comparison holds the
runtime and inputs fixed across the native and adapter paths.

## Input and output checks

| Check | Observation |
|---|---|
| Six [file inputs](../tests/data/README.md), both modes | Exact CPU agreement at P0–P4. The 6LYZ CLI checked 37, 1,030, 38, 30 and 8,484 fields. |
| GYD, FP32, two EDM steps | Native repeats, adapter sampling, propagation and independent rollout agreed on coordinates and frame times. |
| 6LYZ, installed adapter wheel, RTX 4070 Ti | The CLI archive retained one 1,000-atom equilibrium frame, four disulfides and the parser settings. Its coordinate SHA-256 matched the [mixed BF16 record](output_parity_bf16.json). |
| 6LYZ, CPU preview | Both the packaged and source runtimes reached a GPU-only Triton kernel during sampling. Input parity runs on CPU. |

## GPU output parity

The [measurement script](../scripts/measure_output_parity.py) uses 200 EDM
steps per draw at a fixed precision and seed. For deposited structures,
two native runs start from an independent System YAML and the adapter reads
the structure file. Both use query-only MSAs. Records include checkpoint
hashes, device, runtime, exact comparisons, coordinate digests and per-frame
quality flags.

6LYZ uses four deposited disulfides. The equilibrium sample (seed 12)
initializes a 1 ns endpoint and a two-step rollout (seed 7). A separate
structure prediction uses seed 12. For 2HHB the equilibrium sample
includes all four hemes. BioEmu2 checks protein geometry only.

On an NVIDIA GeForce RTX 4070 Ti, both native runs and the adapter agreed
exactly on all five comparisons per precision. The rollout times were
0, 1,000 and 2,000 ps.

| Record | 6LYZ, 1,000 atoms | 2HHB, 4,552 atoms |
|---|---|---|
| [FP32](output_parity_fp32.json) | All four operations matched | Equilibrium sample matched |
| [Mixed BF16](output_parity_bf16.json) | All four operations matched | Equilibrium sample matched |

In both records the 2HHB sample passed `high_quality`. Every 6LYZ frame
failed with `bad_bonds_sulfur` as its first reason. Each path retained
all frames. A single sample and its endpoint cannot establish a rejection
rate or isolate the effect of a bond.

### Extended equilibrium samples

For each additional input, both native runs and the adapter agreed exactly
on all coordinates within each precision on the same GPU. The table shows
the protein `high_quality` verdict for one draw at seed 12.

| Input | Atoms | [FP32](output_parity_extended_fp32.json) | [Mixed BF16](output_parity_extended_bf16.json) |
|---|---:|---|---|
| Paired MSA and one interchain contact | 21 | Pass | Pass |
| 1QFE | 3,888 | Pass | Pass |
| 1H3X | 3,730 | `bad_bonds_sulfur` | `bad_bonds_sulfur` |
| 1A8O | 555 | Pass | Pass |
| 4Q8N | 3,016 | `bad_bonds_sulfur` | Pass |
| DNA / RNA | 60 / 62 | Unchecked | Unchecked |

## Upstream isolation checks

These controls exercise the upstream libraries directly. They explain the
[adapter safeguards](../docs/05_ROADMAP.md#limits-at-the-upstream-boundary).

- **AtomWorks** at [`a958cc9`](https://github.com/RosettaCommons/atomworks/commit/a958cc9fdf89137deefce5ca74b7846074e8c3a4)
  with Biotite 2.0.0 and `build_assembly=None` returned zero SG–SG pairs for
  6LYZ BinaryCIF with either `covale` alone or `covale` and `disulf`.
  Reading numeric connection IDs as strings restored the four deposited
  pairs only when requested. The [upstream patch](https://github.com/RosettaCommons/atomworks/commit/f67db31bf9e1172cd6643a2c3960afdc8b68963f)
  also resolved a masked label through its numeric author ID. The reference
  runtime uses the unpatched package.
- **BioEmu2** merged two single-residue NAG branches. Without links to ASN,
  both copies retained O1. Linking either or both copies removed O1 from
  both in `System.topology`. All four cases reproduced at `8d4a2b7`,
  [`7e434d6`](https://github.com/microsoft/bioemu2/commit/7e434d65d91527a524522e7cd64ecfcbec3a453b)
  and in `bioemu2==0.1.0rc0`.
