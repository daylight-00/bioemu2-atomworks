"""Use an upstream test model by default. Release weights are opt-in."""

import json
import os
from inspect import signature
from pathlib import Path

import bioemu2 as be
import mdtraj as md
import numpy as np
import pytest
import torch
from biotite.structure import AtomArray, AtomArrayStack
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.optim.swa_utils import AveragedModel

from bioemu2_atomworks.data.atomworks_to_system import adapt
from bioemu2_atomworks.data.pipelines import build_bioemu2_pipeline
from bioemu2_atomworks.data.trajectory import atom_array_to_trajectory
from bioemu2_atomworks.inference.engine import (
    BioEmu2InferenceEngine,
    load_result,
    save_result,
)
from bioemu2_atomworks.model.bioemu2 import AtomWorksBioEmu2


@pytest.fixture(scope="module")
def model(tmp_path_factory, local_caches):
    # Use the pinned upstream's own fixture and instantiate a disposable checkpoint.
    config_path = Path(
        os.environ.get(
            "BE2_TEST_CONFIG",
            Path(be.__file__).resolve().parents[2] / "tests/assets/tiny_config.yaml",
        )
    )
    if not config_path.exists():
        pytest.skip("BioEmu2 test configuration requires a source checkout")
    path = tmp_path_factory.mktemp("tiny")
    config = OmegaConf.load(config_path)
    OmegaConf.save({"score_model": config}, path / "config.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(25)
        net = AveragedModel(instantiate(config))
        torch.save(
            {"model_ema": net.state_dict(), "model_fingerprint": "tiny-25"},
            path / "model.ckpt",
        )
    return AtomWorksBioEmu2(
        checkpoint_path=path / "model.ckpt",
        device="cpu",
        precision="32-true",
        matmul_precision=None,
    )


@pytest.fixture
def example():
    a = AtomArray(3)
    a.chain_id = ["A"] * 3
    a.res_id = [1, 2, 3]
    a.res_name = ["GLY", "TYR", "ASP"]
    a.atom_name = ["CA"] * 3
    a.element = ["C"] * 3
    a.set_annotation("chain_type", np.array([6] * 3))
    return a


def test_pipeline(example):
    x = build_bioemu2_pipeline()({"atom_array": example})
    assert x["embedding_input"].num_nodes == x["topology"].n_atoms
    assert x["sampling_batch"].atom_pad_mask.device.type == "cpu"
    assert x["bioemu2"].system.chain_ids == ["A"]


def test_serialization(model, example, tmp_path):
    with BioEmu2InferenceEngine(model=model) as engine:
        outputs = engine(
            {"one": example, "two": adapt(example)},
            mode="structure",
            sampler=be.EDMSampler(num_steps=2, step_scale=1.5),
            seed=42,
            out_dir=tmp_path,
        )
    for x in outputs:
        y = load_result(tmp_path / (x.metadata["example_id"] + ".npz"))
        assert y.kind == "structure"
        assert y.metadata["inputs"] == x.metadata["inputs"]
        assert y.metadata["sampler"] == x.metadata["sampler"]
        assert y.metadata["source"]["path"] == "<local>"
        assert y.metadata["load_options"]["checkpoint_path"] == "<local>"
        assert y.metadata["manual_embeddings"] is None
        assert Path(x.metadata["source"]["path"]).is_dir()
        assert Path(x.metadata["load_options"]["checkpoint_path"]).is_file()
        assert isinstance(y.atoms, AtomArray)
        assert np.array_equal(y.atoms.coord, x.atoms.coord)
        assert np.array_equal(y.atoms.bonds.as_array(), x.atoms.bonds.as_array())
        assert np.array_equal(y.atoms.chain_type, x.atoms.chain_type)


def test_archive_paths(model, example, tmp_path):
    session = model.create_session(example)
    directory = tmp_path / "private-embeddings"
    session.save_embeddings(directory)
    result = model.create_session(example, embeddings_dir=directory).sample(
        sampler=be.EDMSampler(num_steps=2), seed=4
    )
    result.metadata["load_options"]["cache_dir"] = str(tmp_path / "model-cache")
    result.metadata["atomworks.parse_config"] = {
        "ccd_mirror_path": str(tmp_path / "mirror"),
        "cache_dir": "private-cache",
        "build_assembly": None,
    }
    original = json.dumps(result.metadata)
    path = tmp_path / "shared.npz"
    save_result(result, path)
    assert json.dumps(result.metadata) == original
    with np.load(path, allow_pickle=False) as archive:
        serialized = str(archive["metadata"])
    assert str(tmp_path) not in serialized
    assert result.metadata["source"]["path"] not in serialized
    assert result.metadata["load_options"]["checkpoint_path"] not in serialized
    saved = json.loads(serialized)
    assert saved["atomworks.parse_config"] == {
        "ccd_mirror_path": "<local>",
        "cache_dir": "<local>",
        "build_assembly": None,
    }
    assert saved["manual_embeddings"] == "<local>"
    assert saved["inputs"] == result.metadata["inputs"]


def test_embeddings(model, example, tmp_path):
    session = model.create_session(example)
    session.save_embeddings(tmp_path)
    native_meta = json.loads((tmp_path / "metadata.json").read_text())
    for key, value in native_meta.items():
        assert session.context[key] == value
    assert session.context["matmul_precision"] is None
    reloaded = model.create_session(example, embeddings_dir=tmp_path)
    settings = {"sampler": be.EDMSampler(num_steps=2), "seed": 4}
    assert np.array_equal(
        session.sample(**settings).atoms.coord, reloaded.sample(**settings).atoms.coord
    )
    with pytest.raises(ValueError, match="provenance"):
        model.create_session(example, mode="structure", embeddings_dir=tmp_path)
    with (tmp_path / "embeddings.pt").open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(ValueError, match="provenance"):
        model.create_session(example, embeddings_dir=tmp_path)


@pytest.fixture
def deterministic():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def assert_repeat(first, second):
    assert np.array_equal(first.xyz, second.xyz), "Native repeat changed coordinates"
    assert np.array_equal(first.time, second.time)


def check_native(owner, example, tmp_path):
    system = be.System(entities=[be.Protein(sequence="GYD", asym_ids=["A"])])
    msa = be.MSA({"A": ">query\nGYD\n"})

    def native(mode):
        return be.EmuSession(system, owner.model, mode=mode, msa=msa)

    for mode in ("structure", "equilibrium"):
        session = owner.create_session(example, mode=mode)
        sampler = be.EDMSampler(
            num_steps=2, step_scale=1.5 if mode == "structure" else 1.0
        )
        kw = {
            "num_samples": 2,
            "batch_size": 2,
            "sampler": sampler,
            "seed": 12,
            "progress": False,
        }
        expected = native(mode).sample(**kw)
        assert_repeat(expected, native(mode).sample(**kw))
        result = session.sample(**kw)
        assert isinstance(result.atoms, AtomArrayStack)
        assert np.array_equal(expected.xyz * 10, result.atoms.coord)
        assert np.isfinite(result.atoms.coord).all()
    # Native receives exactly the same x0 (including floating point unit conversion).
    start = md.Trajectory(result.atoms.coord / 10, system.topology)
    restored = atom_array_to_trajectory(
        result.atoms, session.data.system, session.data.identity
    )
    assert np.array_equal(start.xyz, restored.xyz)
    kw = {"lag_time_ns": 1.0, "sampler": sampler, "seed": 7, "batch_size": 2}
    expected = native("equilibrium").propagate(start, progress=False, **kw)
    assert_repeat(
        expected, native("equilibrium").propagate(start, progress=False, **kw)
    )
    endpoints = session.propagate(result, **kw)
    assert endpoints.kind == "propagation"
    assert np.array_equal(expected.xyz * 10, endpoints.atoms.coord)
    kw["num_trajectory_steps"] = 2

    def native_paths():
        embeddings = owner.model.embed(system, msa=msa, mode="equilibrium", contacts=[])
        return be.simulate_trajectory_with_embeddings(
            system,
            embeddings,
            x0=start,
            model=owner.model,
            display_propagation_progress=False,
            **kw,
        )

    paths = native_paths()
    for first, second in zip(paths, native_paths(), strict=True):
        assert_repeat(first, second)
    rollout = session.rollout(result, **kw)
    assert rollout.metadata["deterministic"]
    assert (
        rollout.metadata["time_ps"]
        == [t.time.tolist() for t in paths]
        == [[0.0, 1000.0, 2000.0]] * 2
    )
    assert len(rollout.atoms) == len(paths) == 2
    assert (
        rollout.metadata["initial_frames"] == endpoints.metadata["initial_frames"] == 2
    )
    assert rollout.metadata["x0_sha256"] == endpoints.metadata["x0_sha256"]
    save_result(rollout, tmp_path / "rollout.npz")
    loaded = load_result(tmp_path / "rollout.npz")
    for expected_path, actual in zip(paths, loaded.atoms, strict=True):
        assert np.array_equal(expected_path.xyz * 10, actual.coord)
        assert np.isfinite(actual.coord).all()


def test_native(model, example, tmp_path, deterministic):
    check_native(model, example, tmp_path)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=pytest.mark.gpu), "cpu"])
def test_release(example, device, tmp_path, deterministic):
    path = os.environ.get("BE2_CHECKPOINT")
    if not path:
        pytest.skip("Set BE2_CHECKPOINT for released weights")
    if device == "cuda":
        assert torch.cuda.is_available(), "CUDA required"
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in {":4096:8", ":16:8"}, (
            "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic GPU tests"
        )
    owner = AtomWorksBioEmu2(
        checkpoint_path=path, device=device, precision="32-true", matmul_precision=None
    )
    check_native(owner, example, tmp_path)
    check_assembly(owner, example)


def test_engine_path(model, tmp_path):
    from bioemu2_atomworks.data.loading import parse_provenance

    path = Path(__file__).parent / "data" / "6lyz.bcif"
    config = {"build_assembly": None}
    engine = BioEmu2InferenceEngine(model=model, parse_config=config)
    settings = {"sampler": be.EDMSampler(num_steps=2), "seed": 42}
    [result] = engine.run(path, out_dir=tmp_path, **settings)
    assert result.kind == "ensemble"
    assert isinstance(result.atoms, AtomArrayStack)
    assert len(result.atoms) == 1
    assert result.metadata["identity"]["chains"][0]["sequence_source"] == "chain_info"
    assert len(result.metadata["identity"]["single_bonds"]) == 4
    saved = load_result(tmp_path / "0.npz")
    for key, value in parse_provenance(config).items():
        assert saved.metadata[key] == result.metadata[key] == value
    override = {"add_bond_types_from_struct_conn": ["covale"]}
    [other] = engine.run(path, parse_config=override, **settings)
    assert other.metadata["atomworks.parse_config"] == "default"
    assert not other.metadata["identity"]["single_bonds"]


def test_engine_reentry_and_records(model, example, monkeypatch):
    engine = BioEmu2InferenceEngine(model=model)

    def unexpected_load(**kwargs):
        pytest.fail("Engine replaced the supplied model")

    monkeypatch.setattr(be, "load_model", unexpected_load)
    settings = {"sampler": be.EDMSampler(num_steps=2), "seed": 12}
    with engine:
        assert engine.model is model
        [first] = engine.forward((example, {}), **settings)
        assert "atomworks.parse_config" not in first.metadata
    with engine:
        assert engine.model is model
        [second] = engine.run(
            {"sample": {"atom_array": example, "chain_info": {}}}, **settings
        )
        assert second.metadata["example_id"] == "sample"
        assert np.array_equal(first.atoms.coord, second.atoms.coord)
        with pytest.raises(ValueError, match="Duplicate declarations"):
            engine(
                {"sample": {"atom_array": example, "chain_info": {}}},
                adapter_options={"chain_info": {}},
            )


def test_foundry_inference_contract(model, example):
    """Check the shared call surface against an optional Foundry checkout."""
    pytest.importorskip("foundry")
    from foundry.inference_engines.base import BaseInferenceEngine

    inputs = {"sample": {"atom_array": example}}
    engine = BioEmu2InferenceEngine(model=model)
    for cls in (BaseInferenceEngine, BioEmu2InferenceEngine):
        signature(cls).bind(ckpt_path=Path("model.ckpt"))
        signature(cls.initialize).bind(engine)
        signature(cls.__enter__).bind(engine)
        signature(cls.__exit__).bind(engine, None, None, None)
        for method in (cls.run, cls.forward, cls.__call__):
            signature(method).bind(engine, inputs=inputs)

    settings = {"sampler": be.EDMSampler(num_steps=2), "seed": 12}
    with engine as active:
        assert active is engine
        active.initialize()
        [expected] = active.run(inputs, **settings)
        for cls in (BaseInferenceEngine, BioEmu2InferenceEngine):
            for call in (cls.forward, cls.__call__):
                [actual] = call(active, inputs=inputs, **settings)
                assert actual.metadata["example_id"] == "sample"
                np.testing.assert_array_equal(actual.atoms.coord, expected.atoms.coord)
    assert engine.model is model


def test_native_embedding_cache(model, example, monkeypatch, tmp_path):
    monkeypatch.setenv("BIOEMU2_EMBEDS_CACHE", str(tmp_path))
    with BioEmu2InferenceEngine(
        ckpt_path=model.load_options["checkpoint_path"],
        device="cpu",
        precision="32-true",
        matmul_precision=None,
    ) as engine:
        settings = {"sampler": be.EDMSampler(num_steps=2), "seed": 12}
        [first] = engine(example, **settings)
        assert list(tmp_path.rglob("embeddings.pt"))

        def unexpected_embed(*args, **kwargs):
            pytest.fail("Trunk recomputed on a cache hit")

        monkeypatch.setattr(
            engine.model.model.score_model, "compute_trunk_embeddings", unexpected_embed
        )
        second = engine.model.create_session(example)
        assert np.array_equal(first.atoms.coord, second.sample(**settings).atoms.coord)
        endpoints = second.propagate(first, lag_time_ns=1.0, **settings)
        assert endpoints.kind == "propagation"


def test_pipeline_conditioning(model, example):
    from bioemu2.structure.preparation import prepare_structure

    from bioemu2_atomworks.parity.run import compare_inputs

    default = build_bioemu2_pipeline()({"atom_array": example})
    prepared = default["bioemu2"]
    reference = prepare_structure(
        prepared.system, msa=prepared.msa, mode="equilibrium", contacts=[]
    )
    assert torch.equal(
        default["embedding_input"].method_feature, reference.method_feature
    )
    assert model.create_session(prepared).mode == "equilibrium"
    x = build_bioemu2_pipeline(mode="structure")({"atom_array": example})
    d = x["bioemu2"]
    assert model.create_session(d).mode == "structure"
    assert compare_inputs(d.system, d.msa, d).ok
    with pytest.raises(ValueError, match="mode"):
        compare_inputs(d.system, d.msa, d, mode="equilibrium")
    with pytest.raises(ValueError, match="mode"):
        model.create_session(d, mode="equilibrium")
    engine = BioEmu2InferenceEngine(model=model)
    [out] = engine.run(d, sampler=be.EDMSampler(num_steps=2, step_scale=1.5), seed=12)
    assert out.kind == "structure"


def test_native_session_contract(model, example, monkeypatch):
    from bioemu2_atomworks.model._compat import embedding_context, session_embedding

    session = model.create_session(example)
    first = session_embedding(session.native)
    assert isinstance(first, be.TrunkEmbeddings)
    assert session_embedding(session.native) is first
    monkeypatch.setattr(session.native, "_get_embedding", None)
    with pytest.raises(TypeError, match="embedding API"):
        session_embedding(session.native)
    monkeypatch.delattr(model.model, "_matmul_precision")
    with pytest.raises(RuntimeError, match="precision API"):
        embedding_context(model.model, session.data, session.mode)


def test_changed_context_rejected_before_work(model, example, monkeypatch, tmp_path):
    session = model.create_session(example)
    directory = tmp_path / "manual"
    monkeypatch.setattr(
        model.model, "num_steps_recycle", model.model.num_steps_recycle + 1
    )
    with pytest.raises(ValueError, match="embedding context"):
        session.save_embeddings(directory)
    assert not directory.exists()
    with pytest.raises(ValueError, match="embedding context"):
        session.sample()
    with pytest.raises(ValueError, match="embedding context"):
        session.propagate(example, lag_time_ns=1)
    with pytest.raises(ValueError, match="embedding context"):
        session.rollout(example, lag_time_ns=1, num_trajectory_steps=1)
    assert (
        model.create_session(example).context["num_steps_recycle"]
        == model.model.num_steps_recycle
    )


def test_loaded_embedding_rechecks_settings(model, example, monkeypatch, tmp_path):
    model.create_session(example).save_embeddings(tmp_path)
    session = model.create_session(example, embeddings_dir=tmp_path)
    monkeypatch.setattr(model.model, "model_fingerprint", "other-model")
    with pytest.raises(ValueError, match="embedding context"):
        session.sample()


def check_assembly(owner, example):
    # A/B/A forces merging across a different entity. All copy keys exceed U4.
    middle = example.copy()
    middle.chain_id[:] = "B"
    middle.res_name[1] = "ALA"
    atoms = example + middle + example
    atoms.set_annotation("chain_iid", np.repeat(["A_copy1", "B_copy1", "A_copy2"], 3))
    d = adapt(atoms, chain_key="chain_iid")
    system = be.System(
        entities=[
            be.Protein(sequence="GYD", asym_ids=["X1", "X2"]),
            be.Protein(sequence="GAD", asym_ids=["X3"]),
        ]
    )
    assert d.system.model_dump(mode="json") == system.model_dump(mode="json")
    msa = be.MSA({"X1": ">query\nGYD\n", "X2": ">query\nGYD\n", "X3": ">query\nGAD\n"})
    native = be.EmuSession(system, owner.model, mode="equilibrium", msa=msa)
    session = owner.create_session(d)
    kw = {"sampler": be.EDMSampler(num_steps=2), "seed": 17, "progress": False}
    expected = native.sample(num_samples=1, **kw)
    assert_repeat(
        expected,
        be.EmuSession(system, owner.model, mode="equilibrium", msa=msa).sample(
            num_samples=1, **kw
        ),
    )
    out = session.sample(**kw)
    assert np.array_equal(out.atoms.coord, expected.xyz * 10)
    assert list(dict.fromkeys(out.atoms.chain_iid)) == ["A_copy1", "A_copy2", "B_copy1"]
    assert list(dict.fromkeys(out.atoms.native_asym_id)) == ["X1", "X2", "X3"]
    recovered = adapt(out.atoms[0], chain_key="chain_iid")
    assert recovered.system.model_dump(mode="json") == system.model_dump(mode="json")
    assert recovered.identity == d.identity
    start = md.Trajectory(out.atoms.coord / 10, system.topology)
    permuted = out.atoms[:, ::-1]
    restored = atom_array_to_trajectory(permuted, d.system, d.identity)
    np.testing.assert_array_equal(restored.xyz, start.xyz)
    expected = native.propagate(start, lag_time_ns=1, **kw)
    assert_repeat(expected, native.propagate(start, lag_time_ns=1, **kw))
    actual = session.propagate(permuted, lag_time_ns=1, **kw)
    np.testing.assert_array_equal(actual.atoms.coord, expected.xyz * 10)
    np.testing.assert_array_equal(actual.atoms.chain_iid, out.atoms.chain_iid)


def test_mixed_assembly(model, example, deterministic):
    check_assembly(model, example)
