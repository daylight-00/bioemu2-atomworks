"""Correspondence between AtomWorks chains and native normalized entities."""

import itertools
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chain:
    key: str
    chain_id: str
    asym_id: str
    kind: str
    chain_type: int | None
    # One entry per native residue, including unresolved positions.
    residues: tuple[tuple[int, str] | None, ...]
    sequence_source: str | None = None


@dataclass(frozen=True)
class IdentityMap:
    chains: tuple[Chain, ...]  # native order
    chain_key: str
    dropped_water: tuple[str, ...]
    # MDTraj can discard bond orders during native topology construction.
    single_bonds: tuple[tuple[tuple[str, int, str], tuple[str, int, str]], ...] = ()

    @property
    def by_native(self):
        return {c.asym_id: c for c in self.chains}

    @property
    def native_ids(self):
        return {c.key: c.asym_id for c in self.chains}


def asym_ids(keys):
    """Allocate stable replacements even when entity merging reorders copies."""
    reserved = {k for k in keys if re.fullmatch(r"[A-Za-z0-9]{1,4}", k)}
    free = (f"X{i}" for i in itertools.count(1) if f"X{i}" not in reserved)
    out = {k: k if k in reserved else next(free) for k in sorted(keys)}
    if any(len(v) > 4 for v in out.values()):
        raise ValueError("Too many remapped chains")
    return out
