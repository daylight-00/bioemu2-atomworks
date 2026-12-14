import numpy as np
import pytest
from biotite.structure import AtomArrayStack, BondList

from bioemu2_atomworks.inference.engine import (
    BioEmu2InferenceEngine,
    load_result,
    save_result,
)
from bioemu2_atomworks.model.bioemu2 import Result


@pytest.fixture
def paths():
    stack = AtomArrayStack(2, 2)
    stack.bonds = BondList(2, [[0, 1]])
    stack.coord[:] = 0
    return Result([stack, stack.copy()], {"kind": "trajectory"})


def test_failed_write_is_retryable(paths, tmp_path, monkeypatch):
    path = tmp_path / "sample.npz"

    def fail(stream, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", fail)
        with pytest.raises(OSError, match="disk full"):
            save_result(paths, path)
    paths.metadata["extra"] = np.int64(1)
    with pytest.raises(TypeError):
        save_result(paths, path)
    assert not list(tmp_path.iterdir())
    del paths.metadata["extra"]
    save_result(paths, path)
    assert len(load_result(path).atoms) == 2


def test_concurrent_writer(paths, tmp_path, monkeypatch):
    path = tmp_path / "sample.npz"
    save = np.savez_compressed

    def competing_save(stream, **kwargs):
        save(stream, **kwargs)
        path.write_bytes(b"other writer")

    monkeypatch.setattr(np, "savez_compressed", competing_save)
    with pytest.raises(FileExistsError):
        save_result(paths, path)
    assert path.read_bytes() == b"other writer"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("change", ["annotation", "bonds", "missing"])
def test_archive_rejects_mixed_topology(paths, tmp_path, change):
    other = paths.atoms[1]
    if change == "annotation":
        other.res_id[1] = 2
    else:
        other.bonds = BondList(2) if change == "bonds" else None
    with pytest.raises(ValueError, match="shared annotations and bonds"):
        save_result(paths, tmp_path / "sample.npz")
    assert not list(tmp_path.iterdir())


def test_output_preflight(tmp_path, monkeypatch):
    engine = BioEmu2InferenceEngine()
    monkeypatch.setattr(engine, "initialize", lambda: pytest.fail("loaded model"))
    existing = tmp_path / "1.npz"
    existing.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        engine.run(iter(["first", "second"]), out_dir=tmp_path)
    for key in ["../bad", " ", "..", "a\0b", "0"]:
        with pytest.raises(ValueError, match="example ID"):
            engine.run({0: "first", key: "second"}, out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"original"
