import json
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
from atomworks.io.config import ParseConfig

from bioemu2_atomworks.cli import main
from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.data.loading import (
    parse_provenance,
    parse_structure,
    resolve_parse_config,
)

DATA = Path(__file__).parent / "data"
BONDS = "add_bond_types_from_struct_conn"


def test_effective_config():
    config = ParseConfig()
    assert resolve_parse_config(config) is config
    assert parse_provenance(config)["atomworks.parse_config"] == "default"
    assert parse_provenance() == {
        "atomworks.version": version("atomworks"),
        "atomworks.parse_config": {BONDS: ["covale", "disulf"]},
    }
    assert parse_provenance("rcsb") == parse_provenance({"convert_mse_to_met": True})
    assert resolve_parse_config("rcsb").convert_mse_to_met
    assert resolve_parse_config({BONDS: ["covale"]}) == config
    with pytest.raises(TypeError, match="remove_waterz"):
        resolve_parse_config({"remove_waterz": True})
    with pytest.raises(TypeError, match=BONDS):
        resolve_parse_config({BONDS: "disulf"})
    with pytest.raises(ValueError, match="preset"):
        resolve_parse_config("unknown")


@pytest.mark.parametrize(
    "name,total,without_disulf",
    [("6lyz.bcif", 4, 0), ("1h3x.cif.gz", 20, 16)],
)
def test_disulfide_policy(parsed, name, total, without_disulf):
    atoms, info = parsed(name.split(".")[0])
    assert len(adapt(atoms, chain_info=info).system.bonds) == total
    atoms, info = parse_structure(DATA / name, config={BONDS: ["covale"]})
    assert len(adapt(atoms, chain_info=info).system.bonds) == without_disulf


def test_cli_parity_config(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bioemu2-atomworks",
            "parity",
            str(DATA / "1h3x.cif.gz"),
            str(DATA / "gold/1h3x.yaml"),
            "--parse-config",
            '{"build_assembly":null}',
        ],
    )
    main()
    output = capsys.readouterr().out.splitlines()
    assert json.loads(output[-2]) == parse_provenance({"build_assembly": None})
    assert "P4" in output[-1]
