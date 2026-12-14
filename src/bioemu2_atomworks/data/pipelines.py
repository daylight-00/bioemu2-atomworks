"""AtomWorks Compose transforms. No model or device allocation."""

from dataclasses import replace

import torch
from atomworks.ml.transforms.base import Compose, Transform
from bioemu2.structure.preparation import prepare_sampling_inputs, prepare_structure

from ..mode import resolve_mode
from .atomworks_to_system import adapt


class ToBioEmu2(Transform):
    def __init__(self, mode, options):
        self.mode = resolve_mode(mode)
        self.options = options

    def forward(self, data):
        options = dict(self.options)
        for key in ("chain_info", "msa", "contacts", "ligands", "chain_kinds"):
            if key in data:
                if key in options:
                    raise ValueError(f"Duplicate declaration {key}")
                options[key] = data[key]
        d = replace(adapt(data["atom_array"], **options), mode=self.mode)
        data["bioemu2"] = d
        data["embedding_input"] = prepare_structure(
            d.system, msa=d.msa, mode=self.mode, contacts=list(d.contacts)
        )
        data["topology"], data["sampling_batch"] = prepare_sampling_inputs(
            d.system, device=torch.device("cpu")
        )
        return data


def build_bioemu2_pipeline(
    *, mode: str | None = None, pre_transforms=(), **options
) -> Compose:
    """Prepare native CPU features and bind the selected mode to the declaration."""
    return Compose([*pre_transforms, ToBioEmu2(mode, options)])
