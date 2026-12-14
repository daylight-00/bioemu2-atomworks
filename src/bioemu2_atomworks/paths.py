"""Identify actual upstream imports in a checkout or wheel environment."""

import configparser
import importlib.metadata
import importlib.util
import shutil
import subprocess
from pathlib import Path

UPSTREAM_LOCK = Path(__file__).resolve().parents[2] / "reproducibility/UPSTREAM.lock"


def upstream() -> dict:
    spec = importlib.util.find_spec("bioemu2")
    if not spec or not spec.origin:
        raise ImportError(
            "BioEmu2 missing. Source reproducibility/env.sh or install the native extra."
        )
    package = Path(spec.origin).resolve().parent
    lock = configparser.ConfigParser()
    lock.read(UPSTREAM_LOCK)
    result = {
        "path": str(package),
        "locked_commit": lock.get("bioemu2", "commit", fallback=None),
    }
    root = package.parent.parent
    if (
        package.parent.name == "src"
        and (root / ".git").exists()
        and shutil.which("git")
    ):

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True
            ).strip()

        result.update(
            commit=git("rev-parse", "HEAD"),
            modified=bool(git("status", "--porcelain", "--", "src")),
        )
    else:
        try:
            result["version"] = importlib.metadata.version("bioemu2")
        except importlib.metadata.PackageNotFoundError:
            result["version"] = None
    return result
