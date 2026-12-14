"""Translate AtomWorks metadata to BioEmu2 declarations, leaving coordinates out."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

from atomworks.enums import ChainType
from bioemu2 import (
    DNA,
    MSA,
    RNA,
    Branched,
    Contact,
    Ligand,
    ModifiedResidue,
    Protein,
    System,
)
from biotite.structure import AtomArray, info

from .bonds import explicit_bonds
from .identity import Chain, IdentityMap, asym_ids
from .ligands import check_ccd_residue, check_merged_branches, checked_ligand
from .msa import bind_msa

_KINDS = {
    ChainType.POLYPEPTIDE_L: "protein",
    ChainType.DNA: "dna",
    ChainType.RNA: "rna",
    ChainType.NON_POLYMER: "ligand",
    ChainType.BRANCHED: "branched",
    ChainType.WATER: "water",
}
_CHAIN_TYPES = {kind: int(typ) for typ, kind in _KINDS.items()}
_POLYMERS = {"protein": Protein, "dna": DNA, "rna": RNA}
_GENERIC = {"UNK", "UNL", "UNX", "LIG"}


@dataclass(frozen=True)
class AdaptedInput:
    system: System
    identity: IdentityMap
    msa: MSA
    contacts: tuple[Contact, ...]
    msa_source: str
    mode: str | None = None  # Bound only when the pipeline prepares features.


def _only(values, label):
    unique = set(values.tolist())
    if len(unique) != 1:
        raise ValueError(f"Mixed chain ({label}): {unique}")
    return unique.pop()


@lru_cache(maxsize=512)
def _letter(name, kind):
    link = (info.link_type(name) or "").upper()
    tag = {"protein": "PEPTIDE", "dna": "DNA", "rna": "RNA"}[kind]
    if tag not in link:
        raise ValueError(f"Residue {name} does not belong to {kind}")
    return info.one_letter_code(name) or ("X" if kind == "protein" else "N")


def _polymer(kind, asym, record, observed):
    sequence = record.get("processed_entity_canonical_sequence")
    names = list(record.get("res_name", []))
    numbers = [int(n) for n in record.get("res_id", [])]
    source = "chain_info" if sequence or names else "atoms"
    if not names:
        if numbers and numbers != [label[0] for label in observed]:
            raise ValueError(f"{asym}: cannot align residue IDs without residue names")
        names = list(observed.values())
    if not sequence:
        sequence = "".join(_letter(n, kind) for n in names)
    if len(names) != len(sequence):
        raise ValueError(f"{asym}: unaligned sequence and residue names")
    if numbers:
        if len(numbers) != len(names) or len(set(numbers)) != len(names):
            raise ValueError(f"{asym}: ambiguous residue numbering")
        pos = {n: p for p, n in enumerate(numbers)}
    elif len(names) == len(observed):
        pos = None
    else:
        raise ValueError(
            f"{asym}: incomplete structure needs residue IDs in chain_info"
        )
    labels = [None] * len(names)
    for i, (label, name) in enumerate(observed.items()):
        p = pos.get(label[0]) if pos is not None else i
        if p is None or labels[p] is not None or names[p] != name:
            raise ValueError(f"{asym}: residue {label} inconsistent with chain_info")
        labels[p] = label
    polymer = _POLYMERS[kind](sequence=sequence, asym_ids=[asym])
    mods = []
    for p, (name, canonical) in enumerate(
        zip(names, polymer.residue_sequence, strict=True), 1
    ):
        if name != canonical:
            letter = _letter(name, kind)
            if letter != sequence[p - 1] and sequence[p - 1] != (
                "X" if kind == "protein" else "N"
            ):
                raise ValueError(f"{asym}: sequence conflicts with {name} at {p}")
            mods.append(ModifiedResidue(res_id=p, ccd_code=name))
    return (
        _POLYMERS[kind](sequence=sequence, mods=mods, asym_ids=[asym]),
        tuple(labels),
        source,
    )


def adapt(
    atoms: AtomArray,
    *,
    chain_info: Mapping | None = None,
    chain_key: str = "chain_id",
    chain_kinds: Mapping[str, str] | None = None,
    ligands: Mapping[str, Ligand] | None = None,
    msa: MSA | Mapping[str, str] | None = None,
    contacts: Sequence[Contact] = (),
    drop_water: bool = True,
) -> AdaptedInput:
    """All caller declarations use the selected source chain key. Never submits an MSA job."""
    if not isinstance(atoms, AtomArray) or len(atoms) == 0:
        raise ValueError("Expected a nonempty AtomArray")
    if chain_key not in {"chain_id", "chain_iid"}:
        raise ValueError("Select chain_id or chain_iid as the molecule identifier")
    labels = atoms.get_annotation(chain_key).astype(str)
    groups = {}
    for idx, key in enumerate(labels.tolist()):
        groups.setdefault(key, []).append(idx)
    if any(not key.strip() for key in groups):
        raise ValueError("Blank chain identifier")
    chain_info = chain_info or {}
    unused = set(chain_info) - set(groups) - set(atoms.chain_id)
    if unused:
        raise ValueError(f"chain_info contains absent chains: {unused}")
    ids = asym_ids(groups)
    chain_kinds = chain_kinds or {}
    ligands = ligands or {}
    if unknown := (set(chain_kinds) | set(ligands)) - groups.keys():
        raise ValueError(f"Declarations for absent chains: {unknown}")
    chains = {}
    water = []
    entities = []
    lookup = [None] * len(atoms)
    unmapped = set()
    branch_indices = defaultdict(list)
    for key, indices in groups.items():
        asym = ids[key]
        cid = str(_only(atoms.chain_id[indices], key))
        for field in ("transformation_id", "chain_iid", "entity_id", "is_polymer"):
            if hasattr(atoms, field):
                _only(atoms.get_annotation(field)[indices], field)
        if key != cid and key in chain_info and cid in chain_info:
            raise ValueError(f"{key}: duplicate chain_info for copy and chain {cid}")
        record = chain_info.get(key, chain_info.get(cid, {}))
        typ = record.get("chain_type")
        if hasattr(atoms, "chain_type"):
            annotated = ChainType(_only(atoms.chain_type[indices], "chain_type"))
            if typ is not None and ChainType(typ) != annotated:
                raise ValueError(f"{key}: chain_type contradicts chain_info")
            typ = annotated
        if typ is not None:
            typ = ChainType(typ)
        kind = _KINDS.get(typ) if typ is not None else chain_kinds.get(key)
        if not kind or kind not in _KINDS.values():
            raise ValueError(f"{key}: unsupported or missing chain type {typ}")
        if chain_kinds.get(key, kind) != kind:
            raise ValueError(f"{key}: conflicting chain declaration")
        if (
            hasattr(atoms, "is_polymer")
            and kind != "branched"
            and bool(atoms.is_polymer[indices[0]]) != (kind in _POLYMERS)
        ):
            raise ValueError(f"{key}: conflicting is_polymer")
        if record and record.get("has_sequence_heterogeneity"):
            raise ValueError(f"{key}: ambiguous entity sequence")
        if key in ligands and kind != "ligand":
            raise ValueError(f"{key}: ligand declaration on {kind}")
        observed = {}
        atom_labels = []
        seen = set()
        for i in indices:
            label = (int(atoms.res_id[i]), str(atoms.ins_code[i]))
            name = str(atoms.res_name[i])
            atom = (label, str(atoms.atom_name[i]))
            if observed.setdefault(label, name) != name or atom in seen:
                raise ValueError(f"{key}: mixed or duplicate residue/atom {atom}")
            seen.add(atom)
            atom_labels.append(label)
        residues = tuple(observed)
        source = None
        if kind == "water":
            if not drop_water or not set(observed.values()) <= {"HOH", "DOD"}:
                raise ValueError(f"{key}: refused water chain")
            water.append(key)
            continue
        if kind in _POLYMERS:
            entity, residues, source = _polymer(kind, asym, record, observed)
        elif kind == "ligand":
            if len(observed) != 1:
                raise ValueError(f"{key}: expected one ligand per chain")
            name = next(iter(observed.values()))
            if name in {"HOH", "DOD"}:
                raise ValueError(f"{key}: water as ligand")
            if key in ligands:
                declared = ligands[key]
                if declared.asym_ids != [key]:
                    raise ValueError(f"{key}: ligand ID mismatch")
                entity = declared.model_copy(update={"asym_ids": [asym]})
                if (
                    declared.ccd_code
                    and name not in _GENERIC
                    and info.link_type(name)
                    and declared.ccd_code != name
                ):
                    raise ValueError(f"{key}: conflicting CCD ligand declaration")
                if declared.ccd_code != name:
                    unmapped.add(asym)
            else:
                if name in _GENERIC or not info.link_type(name):
                    raise ValueError(f"{key}: ambiguous ligand {name}, supply a Ligand")
                entity = Ligand(asym_ids=[asym], ccd_code=name)
        else:
            if any(n in _GENERIC or not info.link_type(n) for n in observed.values()):
                raise ValueError(f"{key}: unknown branched residue")
            entity = Branched(
                asym_ids=[asym],
                mon_seq=[ModifiedResidue(ccd_code=n) for n in observed.values()],
            )
        entities.append(entity)
        chains[asym] = Chain(
            key,
            cid,
            asym,
            kind,
            _CHAIN_TYPES[kind],
            residues,
            source,
        )
        positions = {r: j for j, r in enumerate(residues, 1) if r is not None}
        for i, label in zip(indices, atom_labels, strict=True):
            lookup[i] = (asym, positions[label])
            if kind == "branched":
                branch_indices[lookup[i]].append(i)
    if not entities:
        raise ValueError("No modeled chains")
    bonds = explicit_bonds(atoms, lookup, chains, unmapped)
    links = defaultdict(set)
    for bond in bonds:
        for atom in (bond.atom1, bond.atom2):
            links[atom.asym_id, atom.res_id].add(atom.name)
    for index, c in enumerate(chains.values()):
        if c.kind == "ligand":
            entities[index] = checked_ligand(
                atoms[groups[c.key]], entities[index], c.key, links[c.asym_id, 1]
            )
        if c.kind == "branched" and len(c.residues) > 1:
            edges = [
                (b.atom1.res_id, b.atom2.res_id)
                for b in bonds
                if b.atom1.asym_id == b.atom2.asym_id == c.asym_id
            ]
            connected = {1}
            for _ in c.residues:
                for u, v in edges:
                    if u in connected or v in connected:
                        connected.update((u, v))
            if len(connected) != len(c.residues):
                raise ValueError(
                    f"{c.key}: branched chain requires explicit connectivity"
                )
    system = System(entities=entities, bonds=bonds)
    check_merged_branches(system, links)
    for (asym, pos), indices in branch_indices.items():
        check_ccd_residue(
            atoms[indices],
            f"{chains[asym].key} residue {pos}",
            links[asym, pos],
            branched=True,
        )
    identity = IdentityMap(
        tuple(chains[c] for c in system.chain_ids),
        chain_key,
        tuple(water),
        tuple(
            (
                (b.atom1.asym_id, b.atom1.res_id, b.atom1.name),
                (b.atom2.asym_id, b.atom2.res_id, b.atom2.name),
            )
            for b in bonds
        ),
    )

    def remap(token):
        if token.asym_id not in identity.native_ids:
            raise ValueError(f"Contact references absent chain {token.asym_id}")
        return token.model_copy(update={"asym_id": identity.native_ids[token.asym_id]})

    contacts = tuple(
        c.model_copy(update={"token1": remap(c.token1), "token2": remap(c.token2)})
        for c in contacts
    )
    system.validate_contacts(list(contacts))
    return AdaptedInput(
        system,
        identity,
        bind_msa(system, identity, msa),
        contacts,
        "query" if msa is None else "caller",
    )
