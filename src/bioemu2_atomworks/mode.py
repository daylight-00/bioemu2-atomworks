"""Shared conditioning policy for transforms, inference and parity."""

MODES = ("structure", "equilibrium")
DEFAULT_MODE = "equilibrium"


def resolve_mode(requested=None, *, prepared=None):
    if requested is None:
        requested = DEFAULT_MODE if prepared is None else prepared
    if requested not in MODES:
        raise ValueError(f"Unknown mode {requested}")
    if prepared is not None and requested != prepared:
        raise ValueError(
            f"Prepared mode {prepared} conflicts with requested mode {requested}"
        )
    return requested
