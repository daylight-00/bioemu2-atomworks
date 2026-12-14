"""Loss-aware MDTraj ↔ Biotite conversions with a canonical atom axis."""

import mdtraj as md
import numpy as np
from bioemu2 import System, map_cif_atom_order
from biotite.structure import AtomArray, AtomArrayStack, BondList, BondType

from .identity import IdentityMap


def topology_record(top):
    return {
        "chains": [c.chain_id for c in top.chains],
        "residues": [(r.chain.index, r.resSeq, r.name) for r in top.residues],
        "atoms": [
            (a.residue.index, a.name, a.element.symbol, a.formal_charge)
            for a in top.atoms
        ],
        "bonds": sorted(
            (*sorted((b[0].index, b[1].index)), str(b.type), b.order) for b in top.bonds
        ),
    }


def trajectory_to_atom_array(
    trajectory: md.Trajectory, identity: IdentityMap, *, squeeze: bool = False
) -> AtomArray | AtomArrayStack:
    """Keep native atom order and convert nm to Å. res_id is the native 1-based position."""
    if (
        not trajectory.n_frames
        or not trajectory.n_atoms
        or not np.isfinite(trajectory.xyz).all()
    ):
        raise ValueError("Empty or nonfinite trajectory")
    top = trajectory.topology
    if [c.chain_id for c in top.chains] != [c.asym_id for c in identity.chains]:
        raise ValueError("Topology chain order does not match identity")
    arrays = AtomArrayStack(trajectory.n_frames, trajectory.n_atoms)
    by_id = identity.by_native
    atoms = list(top.atoms)
    chains = [by_id[a.residue.chain.chain_id] for a in atoms]
    positions = [a.residue.resSeq for a in atoms]
    for c in top.chains:
        if [r.resSeq for r in c.residues] != list(
            range(1, len(by_id[c.chain_id].residues) + 1)
        ):
            raise ValueError(f"Unexpected residue numbering in {c.chain_id}")
    source = [c.residues[p - 1] for c, p in zip(chains, positions, strict=True)]
    for field, values in {
        "chain_id": [c.chain_id for c in chains],
        "native_asym_id": [c.asym_id for c in chains],
        "res_id": positions,
        "source_res_id": [r[0] if r else -1 for r in source],
        "source_ins_code": [r[1] if r else "" for r in source],
        "has_source_residue": [r is not None for r in source],
        "res_name": [a.residue.name for a in atoms],
        "atom_name": [a.name for a in atoms],
        "element": [a.element.symbol.upper() for a in atoms],
        "hetero": [c.kind in ("ligand", "branched") for c in chains],
        "is_polymer": [c.kind in ("protein", "dna", "rna") for c in chains],
    }.items():
        arrays.set_annotation(field, np.asarray(values))
    if identity.chain_key != "chain_id":
        arrays.set_annotation(identity.chain_key, np.array([c.key for c in chains]))
    if all(c.chain_type is not None for c in chains):
        arrays.set_annotation(
            "chain_type", np.array([c.chain_type for c in chains], dtype=int)
        )
    orders = {1: BondType.SINGLE, 2: BondType.DOUBLE, 3: BondType.TRIPLE}
    rows = []
    # MDTraj may reorder bonds. Preserve declaration order in the round trip.
    explicit = {frozenset(pair): i for i, pair in enumerate(identity.single_bonds)}
    declared = [None] * len(explicit)
    for b in top.bonds:
        order = orders.get(b.order, BondType.ANY)
        if explicit:
            pair = frozenset(
                (a.residue.chain.chain_id, a.residue.resSeq, a.name) for a in b
            )
            if pair in explicit:
                if b.order not in (None, 1):
                    raise ValueError("Conflict with explicit single bond")
                declared[explicit.pop(pair)] = (b[0].index, b[1].index, BondType.SINGLE)
                continue
        rows.append((b[0].index, b[1].index, order))
    if explicit:
        raise ValueError("Native topology lost explicit bonds")
    arrays.bonds = BondList(
        len(atoms), np.asarray(rows + declared, dtype=int).reshape(-1, 3)
    )
    arrays.coord = trajectory.xyz * 10.0
    return arrays[0] if squeeze and len(arrays) == 1 else arrays


def _to_native_frame(frame, system, identity, topology):
    if (
        not isinstance(frame, AtomArray)
        or not len(frame)
        or not np.isfinite(frame.coord).all()
    ):
        raise ValueError("Expected nonempty frame with finite coordinates")
    work = frame.copy()
    ids = identity.native_ids
    keys = frame.get_annotation(identity.chain_key).astype(str)
    if set(keys) != set(ids):
        raise ValueError("Starting frame chains do not match the System")
    native = np.array([ids[k] for k in keys])
    if hasattr(frame, "native_asym_id") and not np.array_equal(
        frame.native_asym_id, native
    ):
        raise ValueError("Mismatched native chain annotation")
    work.set_annotation("chain_id", native)
    # Native output is already numbered. Recover source numbering for external frames.
    if not hasattr(frame, "native_asym_id"):
        for chain in identity.chains:
            positions = {r: p for p, r in enumerate(chain.residues, 1) if r is not None}
            for i in np.flatnonzero(native == chain.asym_id):
                key = (int(frame.res_id[i]), str(frame.ins_code[i]))
                if key not in positions:
                    raise ValueError(f"Unmapped residue {key} on {chain.key}")
                work.res_id[i] = positions[key]
    target = {
        (
            a.residue.chain.chain_id,
            a.residue.resSeq,
            a.residue.name,
            a.name,
            a.element.symbol.upper(),
        ): a.index
        for a in topology.atoms
    }
    if len(target) != topology.n_atoms or len(work) != len(target):
        raise ValueError("Starting frame requires every native atom exactly once")
    try:
        indices = [
            target[t]
            for t in zip(
                work.chain_id,
                work.res_id,
                work.res_name,
                work.atom_name,
                work.element,
                strict=True,
            )
        ]
    except KeyError as e:
        raise ValueError(f"Unexpected atom in starting frame: {e}") from e
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate atom in starting frame")
    if frame.bonds is not None:
        found = {
            tuple(sorted((indices[i], indices[j])))
            for i, j, _ in frame.bonds.as_array()
        }
        expected = {tuple(sorted((b[0].index, b[1].index))) for b in topology.bonds}
        if found != expected:
            raise ValueError("Starting frame bond topology mismatch")
    ordered = work[np.argsort(indices)]
    # The native helper validates the same layout and owns unit conversion.
    result = map_cif_atom_order(system, ordered)
    if result.topology != topology or not np.array_equal(
        result.xyz[0], ordered.coord / 10
    ):
        raise ValueError("Native atom mapping disagrees with topology")
    return result


def atom_array_to_trajectory(
    atoms: AtomArray | AtomArrayStack, system: System, identity: IdentityMap
) -> md.Trajectory:
    """Map complete starting frames to native topology in input order."""
    if not isinstance(atoms, (AtomArray, AtomArrayStack)) or not len(atoms):
        raise ValueError("Expected one or more starting frames")
    topology = system.topology
    frames = [atoms] if isinstance(atoms, AtomArray) else atoms
    return md.join([_to_native_frame(f, system, identity, topology) for f in frames])
