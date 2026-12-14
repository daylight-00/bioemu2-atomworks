"""Thin CLI for runtime diagnostics, parity and independent samples."""

import argparse
import json
from pathlib import Path

from .mode import DEFAULT_MODE, MODES


def _parse_config(value):
    from .data.loading import resolve_parse_config

    try:
        options = json.loads(value) if value.lstrip().startswith("{") else value
        return resolve_parse_config(options)
    except (TypeError, ValueError, OSError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main():
    p = argparse.ArgumentParser(prog="bioemu2-atomworks")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    parity = commands.add_parser("parity")
    parity.add_argument("structure", type=Path)
    parity.add_argument("reference", type=Path)
    sample = commands.add_parser("sample")
    sample.add_argument("inputs", nargs="+", type=Path)
    sample.add_argument("--checkpoint-path", type=Path)
    sample.add_argument("--out-dir", type=Path, required=True)
    sample.add_argument("--num-samples", default=1, type=int)
    sample.add_argument("--seed", type=int)
    sample.add_argument("--device", choices=["cpu", "cuda"])
    for parser in (sample, parity):
        parser.add_argument(
            "--parse-config",
            type=_parse_config,
            help="AtomWorks preset name or JSON object of ParseConfig fields",
        )
        parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    args = p.parse_args()
    if args.command == "doctor":
        from .doctor import main as doctor

        doctor()
    elif args.command == "parity":
        from bioemu2 import MSA, Protein, load_system_and_contacts

        from .data.atomworks_to_system import adapt
        from .data.loading import parse_provenance, parse_structure
        from .parity.run import compare_inputs

        atoms, info = parse_structure(args.structure, config=args.parse_config)
        system, contacts = load_system_and_contacts(args.reference)
        if contacts:
            p.error("Use compare_inputs() for references with contacts")
        msa = MSA(
            {
                c: ">query\n" + e.sequence + "\n"
                for e in system.entities
                if isinstance(e, Protein)
                for c in e.asym_ids
            }
        )
        diff = compare_inputs(
            system, msa, adapt(atoms, chain_info=info), mode=args.mode
        )
        print(json.dumps(parse_provenance(args.parse_config)))
        print(diff.checked)
        if diff.missing_levels:
            raise SystemExit(f"No fields compared at {diff.missing_levels}")
        if not diff.ok:
            raise SystemExit(str(diff.differences))
    else:
        import torch

        from .inference.engine import BioEmu2InferenceEngine

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        options = (
            {"precision": "32-true", "matmul_precision": None}
            if device == "cpu"
            else {}
        )
        with BioEmu2InferenceEngine(
            checkpoint_path=args.checkpoint_path,
            device=device,
            parse_config=args.parse_config,
            **options,
        ) as engine:
            engine.run(
                args.inputs,
                mode=args.mode,
                out_dir=args.out_dir,
                num_samples=args.num_samples,
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
