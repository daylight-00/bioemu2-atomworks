"""Optional Foundry training interface. Only the trainer depends on Foundry."""

import torch

from ..model._compat import load_score_model
from .batch import collate_training

__all__ = ["BioEmu2Trainer", "collate_training", "load_score_model"]


def __getattr__(name):
    if name != "BioEmu2Trainer":
        raise AttributeError(name)
    try:
        from foundry.trainers.fabric import FabricTrainer
    except ModuleNotFoundError as exc:
        if exc.name != "foundry":
            raise
        raise ImportError(
            "BioEmu2Trainer requires Foundry 0.x on PYTHONPATH or rc-foundry>=0.2,<1"
        ) from exc

    class BioEmu2Trainer(FabricTrainer):
        """Run a native score model with a caller-supplied scalar objective."""

        def __init__(self, *, loss=None, num_steps_recycle=0, **kwargs):
            super().__init__(**kwargs)
            if not isinstance(num_steps_recycle, int) or num_steps_recycle < 0:
                raise ValueError("Expected a nonnegative recycle count")
            self.num_steps_recycle = num_steps_recycle
            self.loss = loss

        def compute_loss(self, output, batch):
            if self.loss is None:
                raise NotImplementedError(
                    "Pass loss= or override compute_loss(output, batch)"
                )
            return self.loss(output, batch)

        def _step(self, batch):
            output = self.state["model"](
                batch["batch"],
                batch["sigmas"],
                num_steps_recycle=self.num_steps_recycle,
            )
            loss = self.compute_loss(output, batch)
            if (
                not isinstance(loss, torch.Tensor)
                or not loss.is_floating_point()
                or loss.ndim
                or not loss.isfinite()
            ):
                raise ValueError("Expected a finite scalar loss tensor")
            return loss

        def training_step(self, batch, batch_idx, is_accumulating):
            model = self.state["model"]
            with self.fabric.no_backward_sync(model, enabled=is_accumulating):
                loss = self._step(batch)
                if not loss.requires_grad or loss.grad_fn is None:
                    raise ValueError("Loss has no gradient path")
                self.fabric.backward(loss / self.grad_accum_steps)
            if not any(p.grad is not None for p in model.parameters()):
                raise ValueError("Loss did not reach any model parameter")
            self._current_train_return = {
                "loss": loss.detach(),
                "example_id": batch["example_id"],
            }

        @torch.no_grad()
        def validation_step(self, batch, batch_idx, val_loader_name=None):
            return {
                "loss": self._step(batch).detach(),
                "example_id": batch["example_id"],
            }

    # Give Hydra and pickled callbacks the same stable, importable class.
    BioEmu2Trainer.__qualname__ = name
    globals()[name] = BioEmu2Trainer
    return BioEmu2Trainer
