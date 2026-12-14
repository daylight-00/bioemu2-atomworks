"""Align measured coordinates with the unpadded BioEmu2 atom axis."""

import numpy as np
import torch
from biotite.structure import AtomArray

from .identity import IdentityMap


def structure_labels(atoms: AtomArray, identity: IdentityMap, topology) -> dict:
    """Match source positions, insertion codes, residue and atom identities in Å."""
    keys = atoms.get_annotation(identity.chain_key)
    observed = np.isfinite(atoms.coord).all(axis=1)
    if hasattr(atoms, "occupancy"):
        observed &= np.isfinite(atoms.occupancy) & (atoms.occupancy > 0)
    if hasattr(atoms, "is_resolved"):
        observed &= atoms.is_resolved == 1
    source = {}
    for i in np.flatnonzero(observed):
        key = (
            keys[i],
            (atoms.res_id[i], atoms.ins_code[i]),
            atoms.res_name[i],
            atoms.atom_name[i],
            atoms.element[i].upper(),
        )
        if key in source:
            raise ValueError(f"Ambiguous label for {key}")
        source[key] = atoms.coord[i]

    coords = np.full((topology.n_atoms, 3), np.nan, dtype=np.float32)
    chains = identity.by_native
    for atom in topology.atoms:
        residue = atom.residue
        chain = chains[residue.chain.chain_id]
        position = chain.residues[residue.resSeq - 1]
        key = (
            chain.key,
            position,
            residue.name,
            atom.name,
            atom.element.symbol.upper(),
        )
        if key in source:
            coords[atom.index] = source.pop(key)
    targets = torch.from_numpy(coords)
    return {"atom_coords": targets, "atom_mask": targets.isfinite().all(dim=-1)}
