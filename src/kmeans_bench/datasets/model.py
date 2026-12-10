from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class Dataset:
    points: np.ndarray
    labels: np.ndarray | None = None
    means: np.ndarray | None = None
    rare_label: int | None = None
    metadata: dict = field(default_factory=dict)
    rare_labels: tuple[int, ...] = ()

    @property
    def rare_targets(self):
        if self.rare_labels:
            return self.rare_labels
        return () if self.rare_label is None else (self.rare_label,)

    def manifest(self):
        arrays = {"points": self.points, "labels": self.labels, "means": self.means}
        hashes = {
            name: sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()
            for (name, array), dtype in zip(arrays.items(), ("<f8", "<i8", "<f8"))
            if array is not None
        }
        return {"shape": list(self.points.shape), "sha256": hashes, **self.metadata}
