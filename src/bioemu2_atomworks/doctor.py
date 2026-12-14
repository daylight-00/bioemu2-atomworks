"""Report the active runtime without contacting model or MSA services."""

import importlib
import importlib.metadata
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .paths import upstream


def check():
    result = {"python": sys.version.split()[0], "bioemu2": upstream()}
    for name in ("atomworks", "biotite", "torch", "openmm", "mdtraj", "numpy"):
        importlib.import_module(name)
        result[name] = importlib.metadata.version(name)
    native = importlib.import_module("bioemu2")
    if not (Path(native.ASSETS_DIR) / "polymer_templates.pt").is_file():
        raise FileNotFoundError("Missing BioEmu2 polymer templates")
    import torch

    for name in ("cuequivariance-torch", "cuequivariance-ops-torch-cu13", "triton"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    result["cuda_available"] = torch.cuda.is_available()
    return result


def main():
    try:
        with redirect_stdout(sys.stderr):
            report = check()
        print(json.dumps(report, indent=2))
    except (ImportError, OSError, RuntimeError) as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    main()
