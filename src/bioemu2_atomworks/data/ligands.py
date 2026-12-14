"""Check observed heavy atoms before BioEmu2 replaces them with templates."""

from collections import Counter

from atomworks.io.utils.ccd import get_ccd_component_from_biotite
from bioemu2 import Branched, ModifiedResidue


def _heavy_atoms(array):
    return {
        str(name): element.upper()
        for name, element in zip(array.atom_name, array.element, strict=True)
        if element.upper() not in {"H", "D", "T"}
    }


def _edges(array, names):
    return {
        frozenset((a, b))
        for i, j, _ in array.bonds.as_array()
        if (a := array.atom_name[i]) in names and (b := array.atom_name[j]) in names
    }


def _leaving_sites(template):
    heavy = _heavy_atoms(template)
    leaving = set(template.atom_name[template.is_leaving_atom]) & heavy.keys()
    sites = set()
    for edge in _edges(template, heavy):
        if edge & leaving:
            sites.update(edge - leaving)
    return leaving, sites


def check_merged_branches(system, links):
    # At 8d4a2b7 BioEmu2 builds a single template for every copy of an entity.
    for entity in system.entities:
        if not isinstance(entity, Branched) or len(entity.asym_ids) == 1:
            continue
        for pos, code in enumerate(entity.residue_sequence, 1):
            copies = [links[key, pos] for key in entity.asym_ids]
            if len(set(map(frozenset, copies))) == 1:
                continue
            _, sites = _leaving_sites(get_ccd_component_from_biotite(code))
            if len({bool(names & sites) for names in copies}) > 1:
                raise ValueError(
                    f"Merged chains {entity.asym_ids} need different leaving atoms at {code} {pos}"
                )


def check_ccd_residue(atoms, key, links, *, branched):
    """Return whether the native template must omit a linked leaving atom."""
    name = str(atoms.res_name[0])
    template = get_ccd_component_from_biotite(name)
    observed = _heavy_atoms(atoms)
    expected = _heavy_atoms(template)
    # Only native Branched resolves leaving atoms from explicit links.
    removed = False
    if links and (branched or observed != expected):
        leaving, sites = _leaving_sites(template)
        if len(leaving) == 1 and sites & links:
            expected.pop(next(iter(leaving)))
            removed = True
    if observed != expected:
        raise ValueError(
            f"{key}: {name} heavy atom names or elements disagree with CCD"
        )
    if atoms.bonds is not None and _edges(atoms, observed) != _edges(
        template, observed
    ):
        raise ValueError(f"{key}: {name} heavy atom connectivity disagrees with CCD")
    return removed


def checked_ligand(atoms, ligand, key, links):
    """Match CCD connectivity before native template construction."""
    name = str(atoms.res_name[0])
    if name == ligand.ccd_code:
        if check_ccd_residue(atoms, key, links, branched=False):
            return Branched(
                asym_ids=ligand.asym_ids, mon_seq=[ModifiedResidue(ccd_code=name)]
            )
        return ligand
    if ligand.ccd_code:
        elements = _heavy_atoms(
            get_ccd_component_from_biotite(ligand.ccd_code)
        ).values()
    else:
        # Native Ligand validation has already parsed the declaration with RDKit.
        from rdkit import Chem

        mol = (
            Chem.MolFromSmiles(ligand.smiles)
            if ligand.smiles
            else Chem.MolFromInchi(ligand.inchi)
        )
        elements = [
            a.GetSymbol().upper() for a in mol.GetAtoms() if a.GetAtomicNum() != 1
        ]
    if Counter(_heavy_atoms(atoms).values()) != Counter(elements):
        raise ValueError(
            f"{key}: {name} heavy atom composition conflicts with declaration"
        )
    return ligand
