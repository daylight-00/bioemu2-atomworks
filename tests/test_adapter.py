import numpy as np
import pytest
from bioemu2 import MSA, Atom, Bond, Ligand, Protein, System
from biotite.structure import AtomArray, BondList, BondType

from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.parity.run import compare_inputs


def make(names, ids=None, chains=None):
    n = len(names)
    a = AtomArray(n)
    a.chain_id = chains or ["A"] * n
    a.res_id = ids or list(range(1, n + 1))
    a.res_name = names
    a.atom_name = ["CA"] * n
    a.element = ["C"] * n
    return a


def test_incomplete():
    a = make(["ALA", "GLY"], [1, 3])
    record = {
        "processed_entity_canonical_sequence": "AMG",
        "res_name": ["ALA", "MSE", "GLY"],
        "res_id": [1, 2, 3],
    }
    d = adapt(a, chain_info={"A": record}, chain_kinds={"A": "protein"})
    assert d.system.entities[0].sequence == "AMG"
    assert d.system.entities[0].mods[0].res_id == 2
    assert d.identity.chains[0].residues == ((1, ""), None, (3, ""))
    record["res_id"] = [1, 1, 3]
    with pytest.raises(ValueError, match="ambiguous"):
        adapt(a, chain_info={"A": record}, chain_kinds={"A": "protein"})


def test_declarations(parsed):
    a, i = parsed("6lyz")
    for bad in (
        {"chain_kinds": {"B": "protein"}},
        {"chain_kinds": {"A": "rna"}},
        {"msa": {"A": ">q\nWRONG\n"}},
        {"msa": {}},
        {"ligands": {"A": Ligand(asym_ids=["A"], ccd_code="ZN")}},
    ):
        with pytest.raises(ValueError):
            adapt(a, chain_info=i, **bad)
    with pytest.raises(ValueError, match="missing"):
        adapt(make(["ALA"]))
    with pytest.raises(ValueError):
        adapt(make(["ALA", "HOH"]), chain_kinds={"A": "protein"})
    with pytest.raises(ValueError):
        adapt(make(["ALA", "GLY"], [1, 1]), chain_kinds={"A": "protein"})


def test_ligand_and_water():
    a = make(["LIG", "HOH"], chains=["A", "W"])
    kinds = {"A": "ligand", "W": "water"}
    with pytest.raises(ValueError, match="ambiguous"):
        adapt(a, chain_kinds=kinds)
    d = adapt(a, chain_kinds=kinds, ligands={"A": Ligand(asym_ids=["A"], smiles="C")})
    assert d.identity.dropped_water == ("W",)
    assert d.system.entities[0].smiles == "C"


def test_assembly():
    a = make(["ALA", "ALA"], [1, 1])
    a.set_annotation("chain_iid", np.array(["A_copy1", "X1"]))
    a.set_annotation("chain_type", np.array([6, 6]))
    with pytest.raises(ValueError, match="Mixed"):
        adapt(a)
    d = adapt(a, chain_key="chain_iid")
    assert d.system.chain_ids == ["X2", "X1"]
    assert d.identity.native_ids == {"A_copy1": "X2", "X1": "X1"}


def test_assembly_chain_info():
    a = make(["ALA", "GLY"], [1, 3])
    a.set_annotation("chain_iid", np.array(["copy_1"] * 2))
    options = {"chain_key": "chain_iid", "chain_kinds": {"copy_1": "protein"}}
    record = {"res_name": ["ALA", "MET", "GLY"], "res_id": [1, 2, 3]}
    for key in ("A", "copy_1"):
        data = adapt(a, chain_info={key: record}, **options)
        assert data.system.entities[0].sequence == "AMG"
    with pytest.raises(ValueError, match="duplicate chain_info"):
        adapt(
            a,
            chain_info={"A": record, "copy_1": {"res_name": ["ALA", "GLY"]}},
            **options,
        )


def test_covalent():
    a = make(["CYS", "CYS"], [20, 21])
    a.atom_name = ["SG", "SG"]
    a.element = ["S", "S"]
    a.bonds = BondList(2, np.array([[0, 1, BondType.SINGLE]]))
    d = adapt(a, chain_kinds={"A": "protein"})
    atoms = [Atom(asym_id="A", res_id=p, res_name="CYS", name="SG") for p in (1, 2)]
    ref = System(
        entities=[Protein(sequence="CC", asym_ids=["A"])],
        bonds=[Bond(atom1=atoms[0], atom2=atoms[1])],
    )
    diff = compare_inputs(ref, MSA({"A": ">query\nCC\n"}), d)
    assert diff.ok, diff.differences
    import mdtraj as md

    from bioemu2_atomworks.data.trajectory import trajectory_to_atom_array

    top = d.system.topology
    t = md.Trajectory(np.zeros((1, top.n_atoms, 3)), top)
    restored = trajectory_to_atom_array(t, d.identity, squeeze=True)
    assert adapt(restored).system.model_dump(mode="json") == d.system.model_dump(
        mode="json"
    )
    a.bonds = BondList(2, np.array([[0, 1, BondType.DOUBLE]]))
    with pytest.raises(ValueError, match="single bonds"):
        adapt(a, chain_kinds={"A": "protein"})


def test_paired_msa():
    a = make(["GLY", "ALA"], chains=["A", "B"])
    kinds = {"A": "protein", "B": "protein"}
    rows = {"A": ">a\nG\n>x\nG\n", "B": ">b\nA\n>y\nA\n"}
    d = adapt(a, chain_kinds=kinds, msa=MSA(rows, rows))
    assert dict(d.msa.paired_a3m) == rows
    with pytest.raises(ValueError, match="row counts"):
        adapt(a, chain_kinds=kinds, msa=MSA(rows, {**rows, "B": ">b\nA\n"}))


@pytest.mark.parametrize(
    "kind,names,seq",
    [("rna", ["A", "C", "U"], "ACU"), ("dna", ["DA", "DC", "DT"], "ACT")],
)
def test_nucleic_input(kind, names, seq):
    from bioemu2 import DNA, RNA

    entity = RNA if kind == "rna" else DNA
    expected = System(entities=[entity(sequence=seq, asym_ids=["A"])])
    actual = adapt(make(names), chain_kinds={"A": kind})
    diff = compare_inputs(expected, MSA({}), actual)
    assert diff.ok, diff.differences


def test_mixed_and_invalid(parsed):
    a, i = parsed("6lyz")
    mixed = a.copy()
    mixed.chain_type[-1] = 3
    with pytest.raises(ValueError, match="Mixed"):
        adapt(mixed, chain_info=i)
    with pytest.raises(ValueError, match="absent"):
        adapt(a, chain_info={"Y": i["A"]})
    with pytest.raises(ValueError, match="connectivity"):
        adapt(make(["NAG", "NAG"]), chain_kinds={"A": "branched"})
    with pytest.raises(ValueError, match="conflicting CCD"):
        adapt(
            make(["ZN"]),
            chain_kinds={"A": "ligand"},
            ligands={"A": Ligand(asym_ids=["A"], ccd_code="HEM")},
        )


def test_contact_and_paired_parity():
    from bioemu2.data_interface import Contact, ContactToken

    a = make(["GLY", "ALA", "GLY", "ASP"], [1, 2, 1, 2], ["A", "A", "B", "B"])
    ref = System(
        entities=[
            Protein(sequence="GA", asym_ids=["A"]),
            Protein(sequence="GD", asym_ids=["B"]),
        ]
    )
    contact = Contact(
        token1=ContactToken(asym_id="A", res_id=1),
        token2=ContactToken(asym_id="B", res_id=2),
    )
    rows = {"A": ">a\nGA\n>pair\nG-\n", "B": ">b\nGD\n>pair\n-D\n"}
    actual = adapt(
        a,
        chain_kinds={"A": "protein", "B": "protein"},
        msa=MSA(rows, rows),
        contacts=[contact],
    )
    report = compare_inputs(ref, MSA(rows, rows), actual, reference_contacts=[contact])
    assert report.ok, report.differences


def test_partial_chain_info_preserves_missing_residue():
    a = make(["ALA", "GLY"], [1, 3])
    record = {"res_id": [1, 2, 3], "res_name": ["ALA", "MET", "GLY"]}
    kinds = {"A": "protein"}
    d = adapt(a, chain_info={"A": record}, chain_kinds=kinds)
    assert d.system.entities[0].sequence == "AMG"
    assert d.identity.chains[0].sequence_source == "chain_info"
    assert d.identity.chains[0].residues == ((1, ""), None, (3, ""))
    assert adapt(a, chain_kinds=kinds).system.entities[0].sequence == "AG"
    for bad in (
        {"res_id": [1, 2, 3]},
        {"res_name": record["res_name"]},
        {"res_name": ["ALA", "MET"]},
        {"res_id": [1, 2]},
    ):
        with pytest.raises(ValueError):
            adapt(a, chain_info={"A": bad}, chain_kinds=kinds)


@pytest.mark.parametrize("field,value", [("element", "C"), ("atom_name", "C1")])
def test_ccd_atom_mismatch(parsed, field, value):
    atoms, info = parsed("4q8n")
    a = atoms.copy()
    mask = a.res_name == "ZN"
    assert mask.sum() == 1
    getattr(a, field)[mask] = value
    with pytest.raises(ValueError, match="ZN"):
        adapt(a, chain_info=info)


def test_declared_ligand_composition():
    a = make(["LIG"])
    for ligand in (
        Ligand(asym_ids=["A"], smiles="CO"),
        Ligand(asym_ids=["A"], ccd_code="ZN"),
    ):
        with pytest.raises(ValueError, match="heavy atom"):
            adapt(a, chain_kinds={"A": "ligand"}, ligands={"A": ligand})


def test_ccd_connectivity(parsed):
    atoms, info = parsed("2hhb")
    a = atoms.copy()
    heme = (a.chain_id == "E") & (a.element != "H")
    u, v = next((i, j) for i, j, _ in a.bonds.as_array() if heme[i] and heme[j])
    a.bonds.remove_bond(u, v)
    with pytest.raises(ValueError, match="connectivity"):
        adapt(a, chain_info=info)
    a.bonds.add_bond(u, v, BondType.ANY)
    assert adapt(a, chain_info=info).system.chain_ids == list("ACBDEGHJ")
    a.bonds = None
    assert adapt(a, chain_info=info).system.chain_ids == list("ACBDEGHJ")


def test_bound_ligand_requires_the_declared_link(parsed):
    atoms, info = parsed("1qfe")
    a = atoms.copy()
    a.bonds = None
    with pytest.raises(ValueError, match="DHS heavy atom"):
        adapt(a, chain_info=info)


def test_merged_branches_cannot_share_different_leaving_atoms(parsed):
    atoms, info = parsed("1h3x")
    a = atoms.copy()
    u, v = next(
        (i, j)
        for i, j, _ in a.bonds.as_array()
        if {a.chain_id[i], a.chain_id[j]} == {"B", "D"}
    )
    a.bonds.remove_bond(u, v)
    with pytest.raises(ValueError, match="different leaving atoms"):
        adapt(a, chain_info=info)


@pytest.mark.parametrize("defect", ["name", "element", "missing", "bond", "extra_bond"])
def test_branched_residue_matches_ccd(parsed, defect):
    atoms, info = parsed("1h3x")
    a = atoms.copy()
    # Exercise a nonterminal residue in the second copy of a merged entity.
    residue = (a.chain_id == "D") & (a.res_id == 3)
    [carbon] = np.flatnonzero(residue & (a.atom_name == "C2"))
    [oxygen] = np.flatnonzero(residue & (a.atom_name == "O2"))
    if defect == "name":
        a.atom_name[oxygen] = "OX"
    elif defect == "element":
        a.element[oxygen] = "C"
    elif defect == "missing":
        a = a[np.arange(len(a)) != oxygen]
    elif defect == "bond":
        a.bonds.remove_bond(carbon, oxygen)
    else:
        [other] = np.flatnonzero(residue & (a.atom_name == "C5"))
        a.bonds.add_bond(other, oxygen, BondType.SINGLE)
    reason = "connectivity" if "bond" in defect else "names or elements"
    with pytest.raises(ValueError, match=f"D residue 3: BMA heavy atom {reason}"):
        adapt(a, chain_info=info)


def test_single_branched_residue_requires_its_own_link(parsed):
    atoms, _ = parsed("1h3x")
    # Without the donor link, this residue lacks the CCD leaving atom O1.
    a = atoms[(atoms.chain_id == "C") & (atoms.res_id == 1)]
    with pytest.raises(ValueError, match="NAG heavy atom"):
        adapt(a)
