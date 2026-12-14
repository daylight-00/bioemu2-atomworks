"""Export a restored score-model state for the native inference loader."""

import hashlib
from pathlib import Path

import torch


def _fingerprint(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(repr((key, str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.reshape(-1).contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def export_score_model(state_dict, *, config_path, output_dir) -> Path:
    """Write current weights with their trusted native config into a new directory.

    Supply the full native score-model state after Foundry restoration. The
    release loader expects an AveragedModel container. No averaging is applied.
    BioEmu2 appends the configuration digest to the weight fingerprint.
    """
    from bioemu2.model import BioMoaCModel
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.optim.swa_utils import AveragedModel

    config = Path(config_path).read_bytes()
    with torch.random.fork_rng(devices=[]):
        model = instantiate(OmegaConf.create(config.decode()).score_model)
    if not isinstance(model, BioMoaCModel):
        raise TypeError("Expected a native BioMoaCModel")
    model.load_state_dict(state_dict, strict=True)
    state = AveragedModel(model).state_dict()
    payload = {"model_ema": state, "model_fingerprint": _fingerprint(state)}

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = directory / "checkpoint.ckpt"
    metadata = directory / "config.yaml"
    try:
        metadata.write_bytes(config)
        torch.save(payload, checkpoint)
    except BaseException:
        checkpoint.unlink(missing_ok=True)
        metadata.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return checkpoint
