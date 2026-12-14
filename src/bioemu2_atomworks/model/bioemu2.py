"""Delegate model ownership and session operations to BioEmu2."""

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

import bioemu2 as be
import torch
from bioemu2.embedding_cache import digest
from bioemu2.sampling import sampler_from_preset
from biotite.structure import AtomArray, AtomArrayStack

from ..data.atomworks_to_system import AdaptedInput, adapt
from ..data.trajectory import (
    atom_array_to_trajectory,
    topology_record,
    trajectory_to_atom_array,
)
from ..mode import resolve_mode
from ..paths import upstream
from ._compat import embedding_context, session_embedding


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Result:
    """One independent sample set, corresponding endpoints, or separate time series."""

    atoms: AtomArray | AtomArrayStack | list[AtomArrayStack]
    metadata: dict

    @property
    def kind(self) -> str:
        return self.metadata["kind"]


class AtomWorksBioEmu2:
    """Load or reuse a native model and create one session per conditioning context."""

    def __init__(self, *, model=None, **load_options):
        if model is not None and load_options:
            raise ValueError("Model and loading options are exclusive")
        self.model = model if model is not None else be.load_model(**load_options)
        self.source = upstream()
        self.load_options = {k: str(v) for k, v in load_options.items()}

    def create_session(
        self,
        atoms: AtomArray | AdaptedInput,
        *,
        mode: be.SamplingMode | None = None,
        embeddings_dir: str | Path | None = None,
        **options,
    ) -> "Session":
        """Bind an array or prepared declaration, inheriting any pipeline mode."""
        if isinstance(atoms, AdaptedInput):
            if options:
                raise ValueError("Cannot override a prepared input")
            data = atoms
        else:
            data = adapt(atoms, **options)
        return Session(self, data, mode, embeddings_dir)


class Session:
    """Reuse native embeddings for a fixed system, mode, MSA and contacts."""

    def __init__(self, owner, data, mode, embeddings_dir=None):
        mode = resolve_mode(mode, prepared=data.mode)
        self.data = data
        self.owner = owner
        self._mode = mode
        model = owner.model
        self._embedding_context = embedding_context(model, data, mode)
        self._context = dict(
            self._embedding_context,
            topology=digest(topology_record(data.system.topology)),
            revision=owner.source.get("commit") or owner.source.get("version"),
        )
        self.directory = Path(embeddings_dir) if embeddings_dir is not None else None
        embeddings = None
        if self.directory is not None:
            self._check_provenance()
            manifest = json.loads((self.directory / "provenance.json").read_text())
            file = self.directory / "embeddings.pt"
            if manifest.get("inputs") != self.context or manifest.get("sha256") != _sha(
                file
            ):
                raise ValueError("Embedding provenance mismatch")
            embeddings = be.TrunkEmbeddings.load(file, model.device)
        self.native = be.EmuSession(
            data.system,
            model,
            mode,
            msa=data.msa,
            contacts=list(data.contacts),
            embeddings=embeddings,
        )

    @property
    def mode(self) -> be.SamplingMode:
        return self._mode

    @property
    def context(self) -> dict:
        return self._context.copy()

    def _check_context(self):
        model = self.owner.model
        if (
            model is not self.native.model
            or embedding_context(model, self.data, self.mode) != self._embedding_context
        ):
            raise ValueError("Session embedding context changed. Create a new session.")

    def _check_provenance(self):
        if (
            not self.context["model"]
            or not self.context["revision"]
            or self.owner.source.get("modified")
        ):
            raise ValueError(
                "Manual embeddings require a fingerprinted model and identified, clean upstream"
            )

    def save_embeddings(self, directory: str | Path) -> None:
        """Save native embeddings and the manifest checked by create_session."""
        self._check_context()
        self._check_provenance()
        path = Path(directory)
        self.native.save_embeddings(path)
        manifest = {"inputs": self.context, "sha256": _sha(path / "embeddings.pt")}
        (path / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def _result(self, kind, raw, sampler, *, start=None, **settings):
        if start is not None:
            settings.update(
                initial_frames=start.n_frames,
                x0_sha256=hashlib.sha256(start.xyz.tobytes()).hexdigest(),
            )

        def convert(t):
            if digest(topology_record(t.topology)) != self.context["topology"]:
                raise ValueError("Native output topology changed")
            return trajectory_to_atom_array(
                t, self.data.identity, squeeze=kind == "structure"
            )

        if kind == "trajectory":
            settings["time_ps"] = [t.time.tolist() for t in raw]
            atoms = [convert(t) for t in raw]
        else:
            atoms = convert(raw)
        sampler_record = {"type": type(sampler).__name__}
        if is_dataclass(sampler):
            sampler_record.update(
                {
                    k: v
                    for k, v in vars(sampler).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                }
            )
        return Result(
            atoms,
            dict(
                kind=kind,
                inputs=self.context,
                identity=asdict(self.data.identity),
                source=self.owner.source.copy(),
                device=str(self.owner.model.device),
                torch=str(torch.__version__),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                load_options=self.owner.load_options.copy(),
                msa_source=self.data.msa_source,
                manual_embeddings=str(self.directory) if self.directory else None,
                sampler=sampler_record,
                **settings,
            ),
        )

    def sample(
        self,
        num_samples: int = 1,
        *,
        batch_size: int | None = None,
        seed: int | None = None,
        sampler: str | be.Sampler = "edm",
        progress: bool = False,
    ) -> Result:
        """Draw independent predictions or equilibrium samples in the session mode."""
        self._check_context()
        if isinstance(sampler, str):
            sampler = sampler_from_preset(sampler, mode=self.mode)
        settings = {"num_samples": num_samples, "batch_size": batch_size, "seed": seed}
        raw = self.native.sample(**settings, sampler=sampler, progress=progress)
        return self._result(
            "structure" if self.mode == "structure" else "ensemble",
            raw,
            sampler,
            **settings,
        )

    def _start(self, x0):
        self._check_context()
        if self.mode != "equilibrium":
            raise ValueError("Dynamics requires equilibrium mode")
        if isinstance(x0, Result):
            if x0.metadata["inputs"]["topology"] != self.context["topology"]:
                raise ValueError("Result topology mismatch")
            x0 = x0.atoms
        return atom_array_to_trajectory(x0, self.data.system, self.data.identity)

    def propagate(
        self,
        x0: AtomArray | AtomArrayStack | Result,
        *,
        lag_time_ns: float,
        batch_size: int | None = None,
        seed: int | None = None,
        sampler: str | be.Sampler = "edm",
        progress: bool = False,
    ) -> Result:
        """Return one endpoint per starting frame after the requested lag in ns."""
        start = self._start(x0)
        if isinstance(sampler, str):
            sampler = sampler_from_preset(sampler, mode="equilibrium")
        settings = {"lag_time_ns": lag_time_ns, "batch_size": batch_size, "seed": seed}
        raw = self.native.propagate(
            start, sampler=sampler, progress=progress, **settings
        )
        return self._result("propagation", raw, sampler, start=start, **settings)

    def rollout(
        self,
        x0: AtomArray | AtomArrayStack | Result,
        *,
        lag_time_ns: float,
        num_trajectory_steps: int,
        batch_size: int | None = None,
        seed: int | None = None,
        sampler: str | be.Sampler = "edm",
        progress: bool = False,
    ) -> Result:
        """Return one path per starting frame, including time zero and times in ps."""
        start = self._start(x0)
        if isinstance(sampler, str):
            sampler = sampler_from_preset(sampler, mode="equilibrium")
        settings = {
            "lag_time_ns": lag_time_ns,
            "num_trajectory_steps": num_trajectory_steps,
            "batch_size": batch_size,
            "seed": seed,
        }
        raw = be.simulate_trajectory_with_embeddings(
            self.data.system,
            session_embedding(self.native),
            x0=start,
            model=self.owner.model,
            sampler=sampler,
            display_propagation_progress=progress,
            **settings,
        )
        return self._result("trajectory", raw, sampler, start=start, **settings)
