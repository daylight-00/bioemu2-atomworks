"""Read the first asymmetric-unit model and describe the parser settings."""

import json
from collections.abc import Mapping
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

from atomworks.io.config import ParseConfig
from biotite.structure import AtomArray

_BOND_TYPES = ("covale", "disulf")


def resolve_parse_config(parse_config=None) -> ParseConfig:
    """Keep deposited covalent links and disulfides unless explicitly overridden."""
    if isinstance(parse_config, ParseConfig):
        return parse_config
    if isinstance(parse_config, str):
        return ParseConfig.from_preset(
            parse_config, add_bond_types_from_struct_conn=_BOND_TYPES
        )
    if parse_config is None:
        parse_config = {}
    if not isinstance(parse_config, Mapping):
        raise TypeError("Expected a ParseConfig, preset name, mapping or None")
    options = dict(parse_config)
    bonds = options.setdefault("add_bond_types_from_struct_conn", _BOND_TYPES)
    if not isinstance(bonds, (tuple, list)) or not all(
        isinstance(b, str) for b in bonds
    ):
        raise TypeError("add_bond_types_from_struct_conn requires a list of bond types")
    options["add_bond_types_from_struct_conn"] = tuple(bonds)
    return ParseConfig(**options)


def parse_provenance(parse_config=None) -> dict:
    """Record effective differences from the installed AtomWorks defaults."""
    defaults = ParseConfig().to_dict()
    changed = {
        key: value
        for key, value in resolve_parse_config(parse_config).to_dict().items()
        if value != defaults[key]
    }
    return {
        "atomworks.version": version("atomworks"),
        "atomworks.parse_config": json.loads(
            json.dumps(changed or "default", default=str)
        ),
    }


def _parse_source(path, config):
    """AtomWorks matches struct_conn residue IDs against string atom labels."""
    from atomworks.io.utils.io_utils import infer_pdb_file_type, read_any

    if not config.add_bond_types_from_struct_conn or ".catcif:" in str(path):
        return path
    if (config.file_type or infer_pdb_file_type(path)) != "bcif":
        return path
    # Normalize numeric BinaryCIF IDs before AtomWorks applies its own
    # conformer, symmetry and distance policies. Preserve CIF mask markers.
    cif = read_any(path, file_type="bcif")
    links = cif.block.get("struct_conn", {})
    changed = False
    for key in list(links):
        if (
            key.endswith(("_label_seq_id", "_auth_seq_id"))
            and links[key].as_array().dtype.kind in "iu"
        ):
            links[key] = links[key].as_array(str)
            changed = True
    if not changed:
        return path
    source = BytesIO()
    cif.write(source)
    source.seek(0)
    return source


def parse_structure(path: str | Path, *, config=None) -> tuple[AtomArray, dict]:
    from atomworks.io import parse

    config = resolve_parse_config(config)
    parsed = parse(_parse_source(path, config), config=config)
    if isinstance(parsed, list):
        raise TypeError("Variable topology. Select a single model explicitly.")
    return parsed["asym_unit"][0], parsed["chain_info"]
