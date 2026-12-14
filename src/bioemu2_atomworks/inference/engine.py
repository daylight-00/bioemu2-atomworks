"""Resident model with ordered inputs and portable result archives."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

import numpy as np
from atomworks.io.config import ParseConfig
from biotite.structure import AtomArray, AtomArrayStack, BondList

from ..data.atomworks_to_system import AdaptedInput
from ..data.loading import parse_provenance, parse_structure, resolve_parse_config
from ..model.bioemu2 import AtomWorksBioEmu2, Result

type _Input = str | Path | AtomArray | AdaptedInput | tuple[AtomArray, Mapping]
type _ParseOptions = ParseConfig | str | Mapping | None


def _archive_metadata(metadata: dict) -> dict:
    """Keep model and input digests while hiding machine-specific locations."""
    record = metadata.copy()
    for section, paths in (
        ("source", ("path",)),
        ("load_options", ("checkpoint_path", "cache_dir")),
        ("atomworks.parse_config", ("ccd_mirror_path", "cache_dir")),
    ):
        values = metadata.get(section)
        if isinstance(values, dict):
            record[section] = {
                k: "<local>" if k in paths and v not in (None, "None") else v
                for k, v in values.items()
            }
    if record.get("manual_embeddings") is not None:
        record["manual_embeddings"] = "<local>"
    return record


def save_result(output: Result, path: str | Path) -> None:
    """Write a new NPZ with coordinates, topology and path-redacted metadata."""
    trajectory = isinstance(output.atoms, list)
    if trajectory != (output.kind == "trajectory"):
        raise ValueError("Only trajectories use a list of stacks")
    frames = output.atoms if trajectory else [output.atoms]
    if not frames or (
        trajectory and not all(isinstance(a, AtomArrayStack) for a in frames)
    ):
        raise ValueError("Expected a nonempty list of trajectory stacks")
    first = frames[0]
    if first.bonds is None or any(
        not first.equal_annotations(a) or a.bonds is None or first.bonds != a.bonds
        for a in frames[1:]
    ):
        raise ValueError("Archive requires shared annotations and bonds")
    annotations = {
        "ann_" + key: first.get_annotation(key)
        for key in first.get_annotation_categories()
    }
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as f:
        np.savez_compressed(
            f,
            metadata=json.dumps(_archive_metadata(output.metadata)),
            bonds=first.bonds.as_array(),
            coords=np.stack([a.coord for a in frames]),
            **annotations,
        )
        f.close()
        # Publish the complete archive only if the name is still available.
        path.hardlink_to(f.name)


def load_result(path: str | Path) -> Result:
    """Restore the saved frame grouping, annotations, bonds and metadata."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        frames = []
        for coords in archive["coords"]:
            a = (
                AtomArray(len(coords))
                if coords.ndim == 2
                else AtomArrayStack(*coords.shape[:2])
            )
            a.coord = coords
            for key in archive.files:
                if key.startswith("ann_"):
                    a.set_annotation(key[4:], archive[key])
            a.bonds = BondList(a.array_length(), archive["bonds"])
            frames.append(a)
    return Result(frames if meta["kind"] == "trajectory" else frames[0], meta)


def _parsed(item):
    return (
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[0], AtomArray)
        and isinstance(item[1], Mapping)
    )


def _plan_outputs(items, directory):
    planned = {}
    for key, item in items:
        name = str(key)
        if not name.strip() or "\0" in name or Path(name).name != name or name == "..":
            raise ValueError(f"Invalid example ID: {name!r}")
        if name in planned:
            raise ValueError(f"Duplicate example ID: {name!r}")
        path = directory / f"{name}.npz"
        try:
            path.lstat()
        except FileNotFoundError:
            planned[name] = item
        else:
            raise FileExistsError(path)
    directory.mkdir(parents=True, exist_ok=True)
    return planned.items()


class BioEmu2InferenceEngine:
    """Sample ordered inputs with one resident BioEmu2 wrapper."""

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        *,
        model: AtomWorksBioEmu2 | None = None,
        parse_config: _ParseOptions = None,
        **load_options,
    ) -> None:
        if ckpt_path is not None:
            if "checkpoint_path" in load_options:
                raise ValueError("Duplicate checkpoint path")
            load_options["checkpoint_path"] = ckpt_path
        self.parse_config = resolve_parse_config(parse_config)
        self._model = model
        self._owns_model = model is None
        self._options = load_options
        if model is not None and load_options:
            raise ValueError("Pass a wrapper or load options")

    def initialize(self) -> Self:
        """Load once, reusing a caller-supplied wrapper when present."""
        if self._model is None:
            self._model = AtomWorksBioEmu2(**self._options)
        return self

    __enter__ = initialize

    @property
    def model(self) -> AtomWorksBioEmu2:
        return self.initialize()._model

    def __exit__(self, *exc):
        if self._owns_model:
            self._model = None

    def run(
        self,
        inputs: _Input | Iterable[_Input] | Mapping[str, _Input | Mapping],
        *,
        mode: str | None = None,
        out_dir: str | Path | None = None,
        adapter_options: Mapping | None = None,
        parse_config: _ParseOptions = None,
        **sample,
    ) -> list[Result]:
        """Sample each input in order, optionally saving one archive per ID."""
        if isinstance(inputs, (str, Path, AtomArray, AdaptedInput)) or _parsed(inputs):
            inputs = [inputs]
        items = inputs.items() if isinstance(inputs, Mapping) else enumerate(inputs)
        if out_dir is not None:
            out_dir = Path(out_dir)
            items = _plan_outputs(items, out_dir)
        config = (
            self.parse_config
            if parse_config is None
            else resolve_parse_config(parse_config)
        )
        outputs = []
        for key, item in items:
            options = dict(adapter_options or {})
            if isinstance(item, Mapping):
                record = dict(item)
                item = record.pop("atom_array")
                if duplicates := record.keys() & options.keys():
                    raise ValueError(f"Duplicate declarations: {duplicates}")
                options.update(record)
            from_file = isinstance(item, (str, Path))
            if from_file:
                item = parse_structure(item, config=config)
            if _parsed(item):
                item, info = item
                if "chain_info" in options:
                    raise ValueError("Parsed input already supplies chain_info")
                options["chain_info"] = info
            session = self.model.create_session(item, mode=mode, **options)
            result = session.sample(**sample)
            if from_file:
                result.metadata.update(parse_provenance(config))
            result.metadata["example_id"] = str(key)
            if out_dir is not None:
                save_result(result, out_dir / f"{key}.npz")
            outputs.append(result)
        return outputs

    forward = run
    __call__ = run
