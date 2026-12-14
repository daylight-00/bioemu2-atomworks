"""Check data alignment and gradient plumbing without selecting a scientific loss."""

import os
from inspect import signature

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from bioemu2_atomworks.data.pipelines import build_bioemu2_pipeline
from bioemu2_atomworks.model.bioemu2 import AtomWorksBioEmu2
from bioemu2_atomworks.training import (
    collate_training,
    export_score_model,
    load_score_model,
)


def record(mode="equilibrium", n=3):
    atoms = AtomArray(n)
    atoms.chain_id = ["A"] * n
    atoms.res_id = np.arange(10, 10 + n)
    atoms.res_name = ["GLY", "TYR", "ASP"][:n]
    atoms.atom_name = ["CA"] * n
    atoms.element = ["C"] * n
    atoms.coord = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    example = build_bioemu2_pipeline(mode=mode, attach_labels=True)(
        {"atom_array": atoms, "chain_kinds": {"A": "protein"}}
    )
    example["noisy_coords"] = torch.randn_like(example["embedding_input"].coords)
    example["sigma"] = 1.0
    example["example_id"] = mode
    return example


@pytest.mark.parametrize(
    "key,count",
    [
        ("6lyz", 1000),
        ("1a8o", 552),
        ("1qfe", 3888),
        ("1h3x", 3514),
        ("4q8n", 2805),
        ("2hhb", 4552),
    ],
)
def test_deposited_labels(parsed, key, count):
    atoms, info = parsed(key)
    r = build_bioemu2_pipeline(attach_labels=True)(
        {"atom_array": atoms, "chain_info": info}
    )
    labels = r["labels"]
    mask = labels["atom_mask"]
    assert mask.sum() == count
    assert labels["atom_coords"][~mask].isnan().all()
    assert len(mask) == r["embedding_input"].num_nodes
    assert not r["embedding_input"].coords.any()


def test_copy_labels_and_insertion_codes():
    a = AtomArray(4)
    a.chain_id = ["A"] * 4
    a.res_id = [9] * 4
    a.ins_code = ["", "B", "", "B"]
    a.set_annotation("chain_iid", np.array(["copy_2"] * 2 + ["copy_1"] * 2))
    a.atom_name = ["CA"] * 4
    a.res_name = ["GLY", "ALA"] * 2
    a.element = ["C"] * 4
    a.coord = np.arange(12, dtype=np.float32).reshape(4, 3)
    a.set_annotation("occupancy", np.array([1.0, 1.0, 0.0, 1.0]))
    a.coord[1] = np.nan
    pipeline = build_bioemu2_pipeline(
        attach_labels=True,
        chain_key="chain_iid",
        chain_kinds={"copy_1": "protein", "copy_2": "protein"},
    )
    r = pipeline({"atom_array": a})
    coords = r["labels"]["atom_coords"]
    assert r["labels"]["atom_mask"].sum() == 2
    for atom in r["topology"].atoms:
        if atom.name != "CA":
            continue
        residue = atom.residue
        chain = r["bioemu2"].identity.by_native[residue.chain.chain_id]
        i = (0 if chain.key == "copy_2" else 2) + residue.resSeq - 1
        if i in (0, 3):
            np.testing.assert_array_equal(coords[atom.index], a.coord[i])
        else:
            assert coords[atom.index].isnan().all()


def test_training_collation():
    first, second = record(n=2), record()
    second.update(coords_cond=second["noisy_coords"] + 2, lag_time_ns=0.25)
    result = collate_training([first, second])
    batch = result["batch"]
    labels = result["labels"]
    assert batch.is_dynamics_conditioned.tolist() == [[False], [True]]
    assert batch.dt.tolist() == [[0.0], [250.0]]
    assert labels["atom_mask"].sum(1).tolist() == [2, 3]
    assert labels["atom_coords"].shape == batch.coords.shape
    assert not labels["atom_mask"][~batch.atom_pad_mask].any()
    for i, r in enumerate([first, second]):
        torch.testing.assert_close(
            batch.coords[i, batch.atom_pad_mask[i]], r["noisy_coords"]
        )
        np.testing.assert_array_equal(
            labels["atom_coords"][i, labels["atom_mask"][i]], r["atom_array"].coord
        )
    assert not first["embedding_input"].coords.any()
    assert not second["embedding_input"].coords.any()


def test_labels_opt_in_and_missing_residue():
    atoms = record()["atom_array"][[0, 2]]
    info = {"A": {"res_id": [10, 11, 12], "res_name": ["GLY", "TYR", "ASP"]}}
    args = {"atom_array": atoms, "chain_info": info, "chain_kinds": {"A": "protein"}}
    assert "labels" not in build_bioemu2_pipeline()(args.copy())
    pipe = build_bioemu2_pipeline(attach_labels=True)
    labeled = pipe(args.copy())
    labels = labeled["labels"]
    assert labels["atom_mask"].sum() == 2
    assert [
        a.residue.resSeq
        for a in labeled["topology"].atoms
        if labels["atom_mask"][a.index]
    ] == [1, 3]
    with pytest.raises(ValueError, match="labels"):
        pipe({**args, "labels": {}})
    with pytest.raises(ValueError, match="noisy_coords"):
        collate_training([labeled])


def test_invalid_training_inputs():
    r = record("structure")
    for changes in (
        {"sigma": 0},
        {"sigma": float("nan")},
        {"noisy_coords": torch.zeros(1, 3)},
        {"coords_cond": r["noisy_coords"], "lag_time_ns": 1},
    ):
        with pytest.raises(ValueError):
            collate_training([{**r, **changes}])
    r = record()
    with pytest.raises(ValueError, match="together"):
        collate_training([{**r, "lag_time_ns": 1}])
    r["labels"]["atom_mask"].fill_(False)
    with pytest.raises(ValueError, match="observed"):
        collate_training([r])


def test_native_checkpoint_and_gradients(tiny_checkpoint):
    net = load_score_model(tiny_checkpoint)
    assert net.training
    state = torch.load(tiny_checkpoint, weights_only=True)["model_ema"]
    for name, p in net.named_parameters():
        torch.testing.assert_close(p, state["module." + name], rtol=0, atol=0)
    sample = collate_training([record()])
    out = net(sample["batch"], sample["sigmas"])
    assert out.score.shape == out.denoised_coords.shape == sample["batch"].coords.shape
    assert out.distogram.shape[:3] == (1, 3, 3)
    for field, head in [
        ("denoised_coords", net.structure_module),
        ("distogram", net.distogram_module),
    ]:
        net.zero_grad(set_to_none=True)
        value = getattr(out, field)
        value.backward(torch.ones_like(value), retain_graph=True)
        for part in (head, net.sequence_embedder):
            grads = [p.grad for p in part.parameters() if p.grad is not None]
            assert all(g.isfinite().all() for g in grads) and any(
                g.any() for g in grads
            )


def trainer_for(path, loss=None, **kwargs):
    pytest.importorskip("foundry")
    from foundry.trainers.fabric import FabricTrainer

    from bioemu2_atomworks.training import BioEmu2Trainer

    assert issubclass(BioEmu2Trainer, FabricTrainer)
    for method in ("training_step", "validation_step"):
        assert (
            signature(getattr(BioEmu2Trainer, method)).parameters.keys()
            == signature(getattr(FabricTrainer, method)).parameters.keys()
        )
    trainer = BioEmu2Trainer(
        loss=loss,
        accelerator="cpu",
        strategy="auto",
        devices_per_node=1,
        precision="32-true",
        **kwargs,
    )
    trainer.fabric.launch()
    cfg = OmegaConf.create(
        {
            "model": {
                "net": {
                    "_target_": "bioemu2_atomworks.training.load_score_model",
                    "checkpoint_path": str(path),
                },
                "ema": None,
                "optimizer": {
                    "_target_": "torch.optim.SGD",
                    "lr": 1e-4,
                    "momentum": 0.9,
                },
                "lr_scheduler": {
                    "_target_": "torch.optim.lr_scheduler.StepLR",
                    "step_size": 1,
                },
            }
        }
    )
    trainer.initialize_or_update_trainer_state({"train_cfg": cfg})
    trainer.construct_model()
    trainer.construct_optimizer()
    trainer.construct_scheduler()
    return trainer


def test_foundry_lifecycle(tiny_checkpoint, tmp_path):
    calls = []

    def probe(output, batch):
        calls.append(torch.is_grad_enabled())
        labels = batch["labels"]
        mask = labels["atom_mask"]
        assert mask.any() and (~mask).any()
        assert labels["atom_coords"][~mask].isnan().all()
        return (
            (output.denoised_coords[mask] - labels["atom_coords"][mask]).square().mean()
        )

    trainer = trainer_for(
        tiny_checkpoint,
        probe,
        output_dir=tmp_path,
        max_epochs=1,
        n_examples_per_epoch=2,
        grad_accum_steps=2,
    )
    original = {k: v.clone() for k, v in trainer.state["model"].state_dict().items()}
    examples = [record(n=2), record("structure")]
    loader = DataLoader(examples * 2, batch_size=2, collate_fn=collate_training)
    trainer.fit(loader, {"check": loader})
    assert calls == [True, True, False, False]
    assert trainer.state["global_step"] == 1
    assert not trainer._current_train_return["loss"].requires_grad
    state = trainer.state["model"].state_dict()
    assert any(not torch.equal(v, original[k]) for k, v in state.items())

    restored = trainer_for(tiny_checkpoint, probe)
    restored.setup_model_optimizers_and_schedulers()
    restored.load_checkpoint(tmp_path / "ckpt" / "epoch-0000.ckpt")
    assert restored.state["global_step"] == 1
    torch.testing.assert_close(
        restored.state["model"].state_dict(), state, rtol=0, atol=0
    )
    assert restored.state["optimizer"].state_dict()["state"]
    torch.testing.assert_close(
        restored.state["optimizer"].state_dict(),
        trainer.state["optimizer"].state_dict(),
    )
    assert (
        restored.state["scheduler_cfg"].state_dict()
        == trainer.state["scheduler_cfg"].state_dict()
    )

    exported = export_score_model(
        restored.state["model"].state_dict(),
        config_path=tiny_checkpoint.with_name("config.yaml"),
        output_dir=tmp_path / "export",
    )
    owner = _owner(exported)
    torch.testing.assert_close(
        owner.model.score_model.state_dict(), state, rtol=0, atol=0
    )
    data = examples[0]["bioemu2"]
    previous = _owner(tiny_checkpoint).create_session(data)
    previous.save_embeddings(tmp_path / "cached")
    assert previous.context["model"] != owner.create_session(data).context["model"]
    with pytest.raises(ValueError, match="provenance mismatch"):
        owner.create_session(data, embeddings_dir=tmp_path / "cached")

    from foundry.utils.weights import CheckpointConfig

    resumed = trainer_for(
        tiny_checkpoint, probe, max_epochs=2, n_examples_per_epoch=2, grad_accum_steps=2
    )
    resumed.fit(loader, ckpt_config=CheckpointConfig(path=tmp_path / "ckpt"))
    assert resumed.state["global_step"] == resumed.state["current_epoch"] == 2
    assert resumed.state["scheduler_cfg"].scheduler.last_epoch == 2


def test_foundry_rejects_invalid_loss(tiny_checkpoint):
    trainer = trainer_for(tiny_checkpoint)
    trainer.setup_model_optimizers_and_schedulers()
    data = collate_training([record()])
    with pytest.raises(NotImplementedError, match="compute_loss"):
        trainer.training_step(data, 0, False)
    for bad in [
        torch.tensor(1.0),
        torch.tensor(float("nan")),
        torch.zeros(2),
        torch.tensor(1.0, requires_grad=True) * 2,
    ]:
        trainer.loss = lambda output, batch, bad=bad: bad
        with pytest.raises(ValueError):
            trainer.training_step(data, 0, False)


def test_foundry_preview():
    path = os.environ.get("BE2_CHECKPOINT")
    if not path:
        pytest.skip("Set BE2_CHECKPOINT for released weights")
    trainer = trainer_for(
        path, lambda output, batch: output.denoised_coords.sum(), num_steps_recycle=1
    )
    trainer.setup_model_optimizers_and_schedulers()
    r = record()
    r.update(coords_cond=torch.randn_like(r["noisy_coords"]), lag_time_ns=1.0)
    trainer.training_step(collate_training([r]), 0, False)
    model = trainer.state["model"]
    for part in [model.sequence_embedder, model.structure_module]:
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grads) and any(g.any() for g in grads)


def test_foundry_stale_gradients_cannot_hide_disconnected_loss(tiny_checkpoint):
    trainer = trainer_for(
        tiny_checkpoint,
        lambda output, batch: output.denoised_coords.sum(),
        grad_accum_steps=2,
    )
    trainer.setup_model_optimizers_and_schedulers()
    data = collate_training([record()])
    trainer.training_step(data, 0, True)
    assert any(p.grad is not None for p in trainer.state["model"].parameters())
    trainer.loss = lambda output, batch: torch.tensor(1.0, requires_grad=True) * 2
    with pytest.raises(ValueError, match="did not reach"):
        trainer.training_step(data, 1, False)


def _owner(path):
    return AtomWorksBioEmu2(
        checkpoint_path=path, device="cpu", precision="32-true", matmul_precision=None
    )


def test_native_export_tracks_weight_changes_and_rejects_invalid_state(
    tiny_checkpoint, tmp_path
):
    state = load_score_model(tiny_checkpoint).state_dict()
    config = tiny_checkpoint.with_name("config.yaml")

    def export(name):
        return export_score_model(state, config_path=config, output_dir=tmp_path / name)

    first = _owner(export("first")).model.model_fingerprint
    assert first == _owner(export("same")).model.model_fingerprint
    assert first and not first.startswith("tiny-25:")
    with pytest.raises(FileExistsError):
        export("first")
    next(v for v in state.values() if v.is_floating_point()).add_(1)
    assert first != _owner(export("changed")).model.model_fingerprint
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="Missing key"):
        export("invalid")
    assert not (tmp_path / "invalid").exists()
