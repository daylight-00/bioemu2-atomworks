"""Collate caller-provided inputs without choosing a training objective."""

import torch
from bioemu2.structure.batch import batch_collate


def _coords(value, shape, field):
    coords = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if coords.shape != shape or not coords.isfinite().all():
        raise ValueError(f"{field} must be finite with shape {tuple(shape)}")
    return coords


def _scalar(value, field):
    t = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if t.ndim or not t.isfinite() or t <= 0:
        raise ValueError(f"{field} must be a positive finite scalar")
    return t


def collate_training(examples: list[dict]) -> dict:
    """Batch prepared records in native atom order before Fabric device transfer."""
    if not examples:
        raise ValueError("Empty training batch")
    structures, sigmas, targets = [], [], []
    for example in examples:
        if (
            missing := {"embedding_input", "labels", "noisy_coords", "sigma"}
            - example.keys()
        ):
            raise ValueError(f"Missing training fields: {sorted(missing)}")
        features = example["embedding_input"]
        shape = features.coords.shape
        labels = example["labels"]
        coords, mask = labels["atom_coords"], labels["atom_mask"]
        if (
            coords.shape != shape
            or mask.shape != shape[:1]
            or mask.dtype != torch.bool
            or not mask.any()
            or not coords[mask].isfinite().all()
        ):
            raise ValueError("Expected aligned labels with at least one observed atom")
        targets.append((coords, mask))
        noisy = _coords(example["noisy_coords"], shape, "noisy_coords")
        sigmas.append(_scalar(example["sigma"], "sigma"))
        if "coords_cond" in example or "lag_time_ns" in example:
            if example["bioemu2"].mode != "equilibrium":
                raise ValueError("Time conditioning requires equilibrium mode")
            if not {"coords_cond", "lag_time_ns"} <= example.keys():
                raise ValueError("Supply coords_cond and lag_time_ns together")
            cond = _coords(example["coords_cond"], shape, "coords_cond")
            lag = _scalar(example["lag_time_ns"], "lag_time_ns")
            dt = _scalar(lag * 1000, "lag in ps")
            features = features.replace(coords_cond=cond, dt=dt.reshape(1))
        structures.append(features.replace(coords=noisy))

    batch = batch_collate(structures)
    padded = torch.full_like(batch.coords, torch.nan)
    observed = torch.zeros_like(batch.atom_pad_mask)
    for i, (coords, mask) in enumerate(targets):
        padded[i, : len(mask)] = coords
        observed[i, : len(mask)] = mask
    return {
        "batch": batch,
        "sigmas": torch.stack(sigmas),
        "labels": {"atom_coords": padded, "atom_mask": observed},
        "example_id": [item.get("example_id") for item in examples],
    }
