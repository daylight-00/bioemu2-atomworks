import subprocess
import sys

from bioemu2_atomworks.doctor import check


def test_source_and_import_boundary():
    env = check()
    assert env["bioemu2"]["path"]
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pkgutil, sys, importlib, bioemu2_atomworks
assert 'bioemu2' not in sys.modules
for m in pkgutil.walk_packages(bioemu2_atomworks.__path__, 'bioemu2_atomworks.'):
    importlib.import_module(m.name)
assert not {'foundry','esm','esmfold2_atomworks'}.intersection(sys.modules)
""",
        ],
        check=True,
    )
