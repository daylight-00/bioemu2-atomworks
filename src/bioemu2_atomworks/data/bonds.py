"""Only explicit non-backbone connections cross the System boundary."""

from bioemu2 import Atom, Bond
from biotite.structure import BondType


def explicit_bonds(atoms, lookup, chains, unmapped_ligands):
    if atoms.bonds is None:
        return []
    out = []
    for i, j, t in atoms.bonds.as_array():
        left, right = lookup[int(i)], lookup[int(j)]
        if left == right and left is not None:
            continue
        if left is None or right is None:
            if left == right:
                continue
            raise ValueError("Bond to dropped water")
        a, p = left
        b, q = right
        if a == b and abs(p - q) == 1:
            names = (str(atoms.atom_name[i]), str(atoms.atom_name[j]))
            if q < p:
                names = names[::-1]
            kind = chains[a].kind
            if (kind == "protein" and names == ("C", "N")) or (
                kind in {"rna", "dna"} and names == ("O3'", "P")
            ):
                continue
        if t != BondType.SINGLE:
            raise ValueError(
                f"Native System supports only explicit single bonds, got {BondType(t).name}"
            )

        def endpoint(idx, chain, pos):
            if chain in unmapped_ligands:
                raise ValueError(
                    "Cannot infer a bonded atom on a declared ligand with different names"
                )
            return Atom(
                asym_id=chain,
                res_id=pos,
                res_name=str(atoms.res_name[idx]),
                name=str(atoms.atom_name[idx]),
            )

        out.append(Bond(atom1=endpoint(i, a, p), atom2=endpoint(j, b, q)))
    return out
