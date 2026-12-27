"""Reject cross-model latent pools and checkpoints before they can train silently."""


def validate_backend_family(metadata, expected_backend, *, source):
    """Historical files without model identity belong to the SD3 implementation."""
    if not isinstance(metadata, dict):
        raise ValueError(f"{source}: model metadata must be a dictionary")
    identity = metadata.get("model_identity")
    if identity is not None and not isinstance(identity, dict):
        raise ValueError(f"{source}: model_identity must be a dictionary")
    # Run args declare the family at top level; files declaring nothing are SD3.
    saved_backend = (identity.get("model_backend") if identity is not None
                     else metadata.get("model_backend") or "sd3")
    if saved_backend != expected_backend:
        raise ValueError(f"{source}: model backend mismatch: saved {saved_backend!r}, "
                         f"requested {expected_backend!r}; unmarked legacy files are SD3 only")


def validate_model_metadata(metadata, expected_identity, *, source, kind="head"):
    """Validate the schema stored under meta/model_identity (or trainer state).

    Pool compatibility concerns its VAE/latent representation, independently of
    the chosen head architecture. Heads and resumes also require matching model
    and head schemas. Legacy SD3 files remain readable by the SD3 backend only.
    """
    if kind not in {"head", "pool", "resume"}:
        raise ValueError(f"Unknown model metadata kind: {kind}")
    if not isinstance(metadata, dict) or not isinstance(expected_identity, dict):
        raise ValueError(f"{source}: metadata and expected identity must be dictionaries")
    validate_backend_family(metadata, expected_identity["model_backend"], source=source)
    saved = metadata.get("model_identity")
    if saved is None:
        return
    # The local model path differs between machines; revision and config hashes identify the model.
    keys = ("model_backend", "revision", "latent") if kind == "pool" else expected_identity.keys() - {"model"}
    for key in keys:
        if key not in saved or saved[key] != expected_identity.get(key):
            raise ValueError(f"{source}: incompatible {kind} model identity field {key!r}: "
                             f"saved {saved.get(key)!r}, expected {expected_identity.get(key)!r}")
