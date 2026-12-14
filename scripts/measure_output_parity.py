"""Compare deterministic preview runs against independent native inputs on CUDA."""

import argparse
import configparser
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import bioemu2 as be
import mdtraj as md
import numpy as np
import torch
from bioemu2.data_interface import ContactToken
from biotite.structure import AtomArray

from bioemu2_atomworks.data.loading import parse_provenance, parse_structure
from bioemu2_atomworks.data.trajectory import atom_array_to_trajectory
from bioemu2_atomworks.model.bioemu2 import AtomWorksBioEmu2
from bioemu2_atomworks.parity.run import compare_inputs
from bioemu2_atomworks.paths import UPSTREAM_LOCK, upstream

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data"
PRECISIONS = ("32-true", "bf16-mixed")


def provenance(checkpoint):
    lock = configparser.ConfigParser()
    lock.read(UPSTREAM_LOCK)
    preview = dict(lock["bioemu2-preview"])
    for name in ("config.yaml", "checkpoint.ckpt"):
        file = checkpoint if name == "checkpoint.ckpt" else checkpoint.with_name(name)
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != preview[name + ".sha256"]:
            raise ValueError(f"Unexpected {name} digest")
    source = upstream()
    if source.get("commit") != lock["bioemu2"]["commit"] or source["modified"]:
        raise ValueError("Expected the clean BioEmu2 source revision in UPSTREAM.lock")

    def git(*args):
        return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()

    return {
        "adapter_commit": git("rev-parse", "HEAD"),
        "modified": bool(
            git(
                "status",
                "--porcelain",
                "--",
                "src",
                "scripts",
                "tests/data",
                "reproducibility/UPSTREAM.lock",
            )
        ),
        "bioemu2_commit": source["commit"],
        "preview": preview,
        "device": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in ("numpy", "biotite", "mdtraj", "cuequivariance-torch", "triton")
        },
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        **parse_provenance(),
    }


def measure(label, run):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = run()
    torch.cuda.synchronize()
    print(
        f"{label} {perf_counter() - start:.2f}s {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB",
        flush=True,
    )
    return result


def compare(native, repeat, result, session, system):
    """Check one sample, endpoint or path, retaining every quality verdict."""
    if result.kind == "trajectory":
        [native], [repeat], [atoms] = native, repeat, result.atoms
        assert result.metadata["time_ps"] == [native.time.tolist()] == [[0, 1000, 2000]]
    else:
        atoms = result.atoms
    assert native.topology == repeat.topology == system.topology
    np.testing.assert_array_equal(native.time, repeat.time)
    np.testing.assert_array_equal(native.xyz, repeat.xyz)
    restored = atom_array_to_trajectory(
        atoms, session.data.system, session.data.identity
    )
    assert native.topology == restored.topology
    assert np.isfinite(atoms.coord).all()
    coords = atoms.coord if atoms.coord.ndim == 3 else atoms.coord[None]
    np.testing.assert_array_equal(native.xyz * 10, coords)
    np.testing.assert_array_equal(restored.xyz, native.xyz * 10 / 10)
    reference = be.check_physicality(native, system=system)
    actual = be.check_physicality(restored, system=session.data.system)
    protein = any(isinstance(entity, be.Protein) for entity in system.entities)
    assert reference.checked == actual.checked == protein
    np.testing.assert_array_equal(reference.passed, actual.passed)
    assert reference.reasons == actual.reasons
    assert result.metadata["sampler"]["num_steps"] == 200
    print(result.kind, "exact", reference.reasons, flush=True)
    return {
        "kind": result.kind,
        "seed": result.metadata["seed"],
        "frames": native.n_frames,
        "atoms": native.n_atoms,
        "native_repeat_exact": True,
        "adapter_exact": True,
        "xyz_angstrom_sha256": hashlib.sha256(coords.tobytes()).hexdigest(),
        "high_quality": reference.passed.tolist() if reference.checked else None,
        "reasons": reference.reasons,
        **{
            k: result.metadata[k]
            for k in ("time_ps", "lag_time_ns", "x0_sha256")
            if k in result.metadata
        },
    }


def run_case(owner, filename, mode, *, rollout=False):
    path = DATA / filename
    system = be.System.from_yaml(DATA / "gold" / (path.name.split(".")[0] + ".yaml"))
    msa = be.MSA(
        {
            chain: f">query\n{entity.sequence}\n"
            for entity in system.entities
            if isinstance(entity, be.Protein)
            for chain in entity.asym_ids
        }
    )
    atoms, info = parse_structure(path)
    session = owner.create_session(atoms, chain_info=info, mode=mode)
    return measure_case(owner, filename, system, msa, session, rollout=rollout)


def synthetic_case(owner, kind):
    contacts = []
    if kind == "paired-contact":
        system = be.System(
            entities=[
                be.Protein(sequence="GA", asym_ids=["A"]),
                be.Protein(sequence="GD", asym_ids=["B"]),
            ]
        )
        rows = {"A": ">a\nGA\n>pair\nG-\n", "B": ">b\nGD\n>pair\n-D\n"}
        msa = be.MSA(rows, rows)
        contacts = [
            be.Contact(
                token1=ContactToken(asym_id="A", res_id=1),
                token2=ContactToken(asym_id="B", res_id=2),
            )
        ]
        atoms = AtomArray(4)
        atoms.chain_id = ["A", "A", "B", "B"]
        atoms.res_id = [1, 2, 1, 2]
        atoms.res_name = ["GLY", "ALA", "GLY", "ASP"]
        atoms.atom_name = ["CA"] * 4
        kinds = {"A": "protein", "B": "protein"}
    else:
        entity, seq, names = {
            "dna": (be.DNA, "ACT", ["DA", "DC", "DT"]),
            "rna": (be.RNA, "ACU", ["A", "C", "U"]),
        }[kind]
        system = be.System(entities=[entity(sequence=seq, asym_ids=["A"])])
        msa = be.MSA({})
        atoms = AtomArray(3)
        atoms.chain_id = ["A"] * 3
        atoms.res_id = [1, 2, 3]
        atoms.res_name = names
        atoms.atom_name = ["C1'"] * 3
        kinds = {"A": kind}
    atoms.element = ["C"] * len(atoms)
    session = owner.create_session(atoms, chain_kinds=kinds, msa=msa, contacts=contacts)
    report = compare_inputs(
        system, msa, session.data, reference_contacts=contacts, mode=session.mode
    )
    assert report.ok, report.differences
    return measure_case(owner, kind, system, msa, session, contacts=contacts)


def measure_case(owner, filename, system, msa, session, *, contacts=(), rollout=False):
    mode = session.mode
    assert session.data.system.model_dump(mode="json") == system.model_dump(mode="json")
    print(filename, mode, flush=True)
    checks = []

    def check(name, native, adapter):
        first = measure(name + " native", native)
        repeat = measure(name + " repeat", native)
        result = measure(name + " adapter", adapter)
        checks.append(compare(first, repeat, result, session, system))
        return first, result

    def native_session():
        return be.EmuSession(
            system, owner.model, mode=mode, msa=msa, contacts=list(contacts)
        )

    sample = {"num_samples": 1, "seed": 12, "progress": False}
    native, samples = check(
        "sample",
        lambda: native_session().sample(**sample),
        lambda: session.sample(**sample),
    )
    if mode == "equilibrium" and filename == "6lyz.bcif":
        # Give both paths the same float32 round trip through Angstroms.
        start = md.Trajectory(native.xyz * 10 / 10, system.topology)
        dynamics = {"lag_time_ns": 1.0, "seed": 7}
        check(
            "propagate",
            lambda: native_session().propagate(start, progress=False, **dynamics),
            lambda: session.propagate(samples, **dynamics),
        )
        if rollout:

            def native_path():
                embedding = owner.model.embed(system, msa=msa, mode=mode, contacts=[])
                return be.simulate_trajectory_with_embeddings(
                    system,
                    embedding,
                    model=owner.model,
                    x0=start,
                    num_trajectory_steps=2,
                    sampler=be.EDMSampler(),
                    display_propagation_progress=False,
                    **dynamics,
                )

            check(
                "rollout",
                native_path,
                lambda: session.rollout(samples, num_trajectory_steps=2, **dynamics),
            )
    return {
        "fixture": filename,
        "msa": "paired"
        if msa.paired_a3m is not None
        else ("query-only" if msa.unpaired_a3m else "empty"),
        "contacts": len(contacts),
        "mode": mode,
        "explicit_bonds": len(system.bonds),
        "autocast_dtype": session.context["autocast_dtype"],
        "matmul_precision": session.context["matmul_precision"],
        "num_steps_recycle": session.context["num_steps_recycle"],
        "sampler": samples.metadata["sampler"],
        "checks": checks,
    }


def run_precision(precision, checkpoint, full, extended):
    print(torch.cuda.get_device_name(), torch.__version__, precision, flush=True)
    if precision == "bf16-mixed" and not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("Native BF16 support required")
    options = (
        {}
        if precision == "bf16-mixed"
        else {"precision": precision, "matmul_precision": None}
    )
    owner = AtomWorksBioEmu2(checkpoint_path=checkpoint, device="cuda", **options)
    if extended:
        cases = [synthetic_case(owner, "paired-contact")]
        for filename in ("1qfe.pdb.gz", "1h3x.cif.gz", "1a8o.cif", "4q8n.cif.gz"):
            cases.append(run_case(owner, filename, "equilibrium"))
        cases.extend(synthetic_case(owner, kind) for kind in ("dna", "rna"))
    else:
        cases = [run_case(owner, "6lyz.bcif", "equilibrium", rollout=full)]
    if full:
        cases.append(run_case(owner, "6lyz.bcif", "structure"))
        cases.append(run_case(owner, "2hhb.cif.gz", "equilibrium"))
    dtype = torch.bfloat16 if precision == "bf16-mixed" else None
    assert all(case["autocast_dtype"] == str(dtype) for case in cases)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=PRECISIONS)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--full",
        action="store_true",
        help="Include rollout, structure prediction and 2HHB",
    )
    suite.add_argument(
        "--extended",
        action="store_true",
        help="Check paired MSA with a contact, 1QFE, 1H3X, 1A8O, 4Q8N, DNA and RNA",
    )
    parser.add_argument(
        "--json", type=Path, help="Write the record after all comparisons pass"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    if os.environ.get("BIOEMU2_EMBEDS_CACHE"):
        parser.error("Unset BIOEMU2_EMBEDS_CACHE for independent native repeats")
    checkpoint = Path(os.environ["BE2_CHECKPOINT"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    record = provenance(checkpoint)
    record["precision"] = args.precision
    record["cases"] = run_precision(
        args.precision, checkpoint, args.full, args.extended
    )
    if args.json:
        args.json.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
