import pytest
from bioemu2 import MSA

from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.parity.run import compare_inputs


@pytest.mark.parametrize("key", ["6lyz", "1a8o", "4q8n", "2hhb", "1qfe", "1h3x"])
@pytest.mark.parametrize("mode", ["structure", "equilibrium"])
def test_independent(key, mode, parsed, reference):
    atoms, info = parsed(key)
    actual = adapt(atoms, chain_info=info)
    diff = compare_inputs(*reference(key), actual, mode=mode)
    assert diff.ok, diff.differences
    assert set(diff.checked) == {"P0", "P1", "P2", "P3", "P4"}
    if key == "2hhb":
        assert actual.system.chain_ids == list("ACBDEGHJ")
    if key == "1a8o":
        assert [m.res_id for m in actual.system.entities[0].mods] == [1, 35, 64, 65]


def test_alignment_negative_control(parsed, reference):
    a, i = parsed("6lyz")
    s, msa = reference("6lyz")
    text = msa.a3m("A")
    diff = compare_inputs(
        s,
        MSA({"A": text + ">extra\n" + s.entities[0].sequence + "\n"}),
        adapt(a, chain_info=i),
    )
    assert not diff.ok
    assert any(k.startswith("P1.") for k in diff.differences)
    assert not any(k.startswith(("P3.", "P4.")) for k in diff.differences)


@pytest.mark.parametrize("empty", ["P0", "P1", "P2", "P3", "P4"])
def test_empty_level_fails(empty):
    from bioemu2_atomworks.parity.compare import Comparison

    report = Comparison()
    for stage in ("P0", "P1", "P2", "P3", "P4"):
        value = {} if stage == empty else {"x": 0}
        report.compare(stage, value, value)
    assert not report.ok
