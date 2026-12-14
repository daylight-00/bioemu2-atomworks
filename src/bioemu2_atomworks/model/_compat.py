"""Private BioEmu2 dependencies for the single-device runtime at 8d4a2b7."""

from bioemu2.embedding_cache import entry_metadata


def embedding_context(model, data, mode):
    """Use public precision settings here once BioEmu2 exposes both."""
    try:
        dtype = model._autocast_dtype
        precision = model._matmul_precision
    except AttributeError as exc:
        raise RuntimeError(
            "BioEmu2 precision API changed or unsupported model"
        ) from exc
    return dict(
        entry_metadata(
            data.system,
            data.msa,
            mode,
            list(data.contacts),
            model.model_fingerprint,
            dtype,
            model.num_steps_recycle,
        ),
        matmul_precision=precision,
    )


def session_embedding(session):
    """Remove when EmuSession exposes cached embeddings or supports rollout."""
    get_embedding = getattr(session, "_get_embedding", None)
    if not callable(get_embedding):
        raise TypeError("BioEmu2 EmuSession embedding API changed")
    return get_embedding()
