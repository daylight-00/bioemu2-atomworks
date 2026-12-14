import mdtraj as md
import numpy as np
import pytest
from biotite.structure import AtomArray, AtomArrayStack, BondList

from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.data.trajectory import (
    atom_array_to_trajectory,
    trajectory_to_atom_array,
)
from bioemu2_atomworks.parity.compare import topology_record


@pytest.mark.parametrize("key", ["6lyz", "1a8o", "4q8n", "2hhb", "1qfe", "1h3x"])
def test_reverse(parsed, key):
    a, i = parsed(key)
    d = adapt(a, chain_info=i)
    top = d.system.topology
    traj = md.Trajectory(np.random.default_rng(1).normal(size=(2, top.n_atoms, 3)), top)
    stack = trajectory_to_atom_array(traj, d.identity)
    assert isinstance(stack, AtomArrayStack)
    assert list(dict.fromkeys(stack.chain_id)) == d.system.chain_ids
    assert stack.bonds.get_bond_count() == top.n_bonds
    assert adapt(stack[0]).system.model_dump(mode="json") == d.system.model_dump(
        mode="json"
    )
    assert np.array_equal(stack.coord, 10 * traj.xyz)
    assert isinstance(
        trajectory_to_atom_array(traj[0], d.identity, squeeze=True), AtomArray
    )
    restored = atom_array_to_trajectory(stack[:, ::-1], d.system, d.identity)
    assert topology_record(restored.topology) == topology_record(top)
    np.testing.assert_allclose(restored.xyz, traj.xyz, atol=5e-7, rtol=0)
    with pytest.raises(ValueError, match="every native atom"):
        atom_array_to_trajectory(stack[:, 1:], d.system, d.identity)
    if key == "4q8n":
        with pytest.raises(ValueError, match="chains"):
            atom_array_to_trajectory(stack[:, :-1], d.system, d.identity)
    stack.bonds = BondList(top.n_atoms)
    with pytest.raises(ValueError, match="bond topology"):
        atom_array_to_trajectory(stack, d.system, d.identity)


def test_native_glycoprotein_example(parsed, reference):
    """Round-trip the notebook's own topology, distinct from deposited 1H3X."""
    from dataclasses import replace

    from bioemu2_atomworks.parity.run import compare_inputs

    system, msa = reference("fc")
    atoms, info = parsed("1h3x")
    identity = adapt(atoms, chain_info=info).identity
    identity = replace(
        identity,
        single_bonds=tuple(
            tuple((a.asym_id, a.res_id, a.name) for a in (bond.atom1, bond.atom2))
            for bond in system.bonds
        ),
    )
    top = system.topology
    assert len(system.bonds) == 22
    assert not any(
        a.name == "O1" and a.residue.chain.chain_id in {"C", "D"} for a in top.atoms
    )
    frame = md.Trajectory(np.zeros((1, top.n_atoms, 3)), top)
    array = trajectory_to_atom_array(frame, identity, squeeze=True)
    restored = adapt(array)
    for mode in ("structure", "equilibrium"):
        diff = compare_inputs(system, msa, restored, mode=mode)
        assert diff.ok, diff.differences
