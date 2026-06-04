"""
PoseSpace abstraction.

A PoseSpace knows three things about the pose vectors a Localizer stores:
  - their dimensionality (how many numbers per pose)
  - the natural range of each axis (used by data.make_synthetic_map and plots)
  - how to combine and compare poses (weighted_mean, distance)

Swapping the PoseSpace is the single line that re-targets the whole pipeline
between Euclidean coordinates, wrapping angles, or (future) a mix.

CompositePose for mixed axes (e.g. (x, y, theta)) is not implemented yet; the
axis_ranges design is what will let it slot in cleanly when needed.
"""

from abc import ABC, abstractmethod
import numpy as np


TWO_PI = 2.0 * np.pi


class PoseSpace(ABC):
    @property
    @abstractmethod
    def dim(self) -> int:
        ...

    @property
    @abstractmethod
    def axis_ranges(self) -> list[tuple[float, float]]:
        ...

    @property
    def axis_labels(self) -> list[str]:
        return [f"axis{i}" for i in range(self.dim)]

    @abstractmethod
    def weighted_mean(self, poses: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Blend poses by weights.

        poses   : (B, K, P) or (K, P)
        weights : (B, K)    or (K,)   -- must sum to 1 along the K axis
        returns : (B, P)    or (P,)
        """

    @abstractmethod
    def distance(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """Pose distance under this space's natural metric.

        p1, p2 : (..., P)
        returns: (...,)   scalar per pose pair
        """

    @abstractmethod
    def serialize(self) -> dict:
        """Plain-dict description; used by Localizer.save."""

    @staticmethod
    def deserialize(spec: dict) -> "PoseSpace":
        kind = spec["kind"]
        if kind == "euclidean":
            return EuclideanPose(spec["dim"])
        if kind == "angle":
            return AnglePose(spec["dim"])
        raise ValueError(f"unknown PoseSpace kind: {kind!r}")


class EuclideanPose(PoseSpace):
    def __init__(self, dim: int):
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def axis_ranges(self) -> list[tuple[float, float]]:
        return [(0.0, 1.0)] * self._dim

    @property
    def axis_labels(self) -> list[str]:
        return ["xyz"[i] if i < 3 else f"x{i}" for i in range(self._dim)]

    def weighted_mean(self, poses, weights):
        poses = np.asarray(poses)
        weights = np.asarray(weights)
        # Broadcast weights over the pose dimension.
        return (poses * weights[..., None]).sum(axis=-2)

    def distance(self, p1, p2):
        d = np.asarray(p1) - np.asarray(p2)
        return np.sqrt((d * d).sum(axis=-1))

    def serialize(self):
        return {"kind": "euclidean", "dim": self._dim}


class AnglePose(PoseSpace):
    """N independent angles, each wrapping in [0, 2π)."""

    def __init__(self, n_angles: int):
        self._dim = int(n_angles)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def axis_ranges(self) -> list[tuple[float, float]]:
        return [(0.0, TWO_PI)] * self._dim

    @property
    def axis_labels(self) -> list[str]:
        if self._dim == 1:
            return ["theta"]
        if self._dim == 2:
            return ["alpha", "beta"]
        return [f"theta{i}" for i in range(self._dim)]

    def weighted_mean(self, poses, weights):
        # Per-axis circular mean: atan2(sum w*sin, sum w*cos).
        poses = np.asarray(poses)
        weights = np.asarray(weights)[..., None]      # (..., K, 1)
        s = (np.sin(poses) * weights).sum(axis=-2)    # (..., P)
        c = (np.cos(poses) * weights).sum(axis=-2)
        return np.mod(np.arctan2(s, c), TWO_PI)

    def distance(self, p1, p2):
        d = np.mod(np.asarray(p1) - np.asarray(p2), TWO_PI)
        d = np.minimum(d, TWO_PI - d)
        return np.sqrt((d * d).sum(axis=-1))

    def serialize(self):
        return {"kind": "angle", "dim": self._dim}
