"""Exercise the GPU measurement's equality checks on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import mdtraj as md
import numpy as np
import pytest

from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.data.trajectory import trajectory_to_atom_array
from bioemu2_atomworks.model.bioemu2 import Result


def test_output_measurement(parsed, reference, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_output_parity import compare

    system, _ = reference("6lyz")
    atoms, info = parsed("6lyz")
    data = adapt(atoms, chain_info=info)
    session = SimpleNamespace(data=data)
    xyz = np.random.default_rng(7).normal(size=(3, system.topology.n_atoms, 3))
    native = md.Trajectory(xyz, system.topology, time=np.array([0, 1000, 2000]))
    repeat = native[:]
    path = trajectory_to_atom_array(native, data.identity)
    result = Result(
        [path],
        {
            "kind": "trajectory",
            "time_ps": [native.time.tolist()],
            "sampler": {"num_steps": 200},
            "seed": 7,
        },
    )

    def measure():
        return compare([native], [repeat], result, session, system)

    # Physical rejection cannot remove frames or count as a parity failure.
    saved = json.loads(json.dumps(measure(), allow_nan=False))
    assert saved["frames"] == 3
    assert saved["high_quality"] == [False] * 3
    assert saved["native_repeat_exact"] and saved["adapter_exact"]
    assert saved["time_ps"] == [[0, 1000, 2000]]
    repeat.xyz[0, 0, 0] += 1
    with pytest.raises(AssertionError):
        measure()
    repeat = native[:]
    result.metadata["time_ps"][0][1] = 1
    with pytest.raises(AssertionError):
        measure()
    result.metadata["time_ps"][0][1] = 1000
    path.coord[-1, 0, 0] += 1
    with pytest.raises(AssertionError):
        measure()
