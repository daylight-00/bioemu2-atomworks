"""Exercise both native CPU preparation paths without model weights."""

from collections.abc import Sequence

import torch
from bioemu2 import MSA, Contact, System
from bioemu2.structure.batch import batch_collate
from bioemu2.structure.preparation import prepare_sampling_inputs, prepare_structure

from ..data.atomworks_to_system import AdaptedInput
from ..mode import resolve_mode
from .compare import Comparison, topology_record


def _levels(system, msa, contacts, mode):
    yield (
        "P0",
        {
            "system": system.model_dump(mode="json"),
            "msa": dict(msa.unpaired_a3m),
            "paired": None if msa.paired_a3m is None else dict(msa.paired_a3m),
            "contacts": [c.model_dump(mode="json") for c in contacts],
        },
    )
    features = prepare_structure(system, msa=msa, mode=mode, contacts=list(contacts))
    yield "P1", features.to_dict()
    yield "P2", batch_collate([features]).to_dict()
    top, batch = prepare_sampling_inputs(system, device=torch.device("cpu"))
    yield "P3", batch.to_dict()
    yield "P4", topology_record(top)


def compare_inputs(
    reference: System,
    reference_msa: MSA,
    adapted: AdaptedInput,
    *,
    reference_contacts: Sequence[Contact] = (),
    mode: str | None = None,
) -> Comparison:
    """Compare independent native and adapted inputs at every level from P0 to P4."""
    mode = resolve_mode(mode, prepared=adapted.mode)
    diff = Comparison()
    expected = _levels(reference, reference_msa, reference_contacts, mode)
    actual = _levels(adapted.system, adapted.msa, adapted.contacts, mode)
    for (level, a), (_, b) in zip(expected, actual, strict=True):
        diff.compare(level, a, b)
    return diff
