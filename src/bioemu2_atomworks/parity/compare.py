"""Field-level exact differences, including non-tensor metadata."""

from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.trajectory import topology_record

__all__ = ["Comparison", "topology_record"]


@dataclass
class Comparison:
    checked: dict[str, int] = field(default_factory=dict)
    differences: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self):
        return not self.missing_levels and not self.differences

    @property
    def missing_levels(self):
        return [k for k in ("P0", "P1", "P2", "P3", "P4") if not self.checked.get(k)]

    def compare(self, path, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(a.keys() | b.keys()):
                if k not in a or k not in b:
                    self.differences[f"{path}.{k}"] = "missing field"
                else:
                    self.compare(f"{path}.{k}", a[k], b[k])
            return
        if isinstance(a, (list, tuple)) and type(a) is type(b):
            if len(a) != len(b):
                self.differences[path] = f"length {len(a)} != {len(b)}"
            else:
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    self.compare(f"{path}[{i}]", x, y)
            return
        level = path.split(".")[0]
        self.checked[level] = self.checked.get(level, 0) + 1
        if type(a) is not type(b):
            self.differences[path] = f"{type(a).__name__} != {type(b).__name__}"
        elif isinstance(a, (torch.Tensor, np.ndarray)):
            if a.dtype != b.dtype or a.shape != b.shape:
                self.differences[path] = (
                    f"{a.dtype}{tuple(a.shape)} != {b.dtype}{tuple(b.shape)}"
                )
            elif not (
                torch.equal(a, b)
                if isinstance(a, torch.Tensor)
                else np.array_equal(a, b)
            ):
                self.differences[path] = f"{int((a != b).sum())} elements differ"
        elif a != b:
            self.differences[path] = f"{a!r} != {b!r}"
