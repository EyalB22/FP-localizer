"""
Data layer for the localizer.

`make_synthetic_map` is the runnable example: it adapts to the chosen PoseSpace
via `axis_ranges`, so swapping AnglePose <-> EuclideanPose in train.py
produces a sensible example dataset with no other edits.

`load_map` / `save_map` are the path you take once you have real fingerprint
data on disk. Same return contract as the synthetic generator.
"""

import numpy as np

from fp_localizer.pose_space import PoseSpace


def make_synthetic_map(pose_space: PoseSpace,
                       grid_size: int = 100,
                       d_in: int = 32,
                       seed: int = 0):
    """Synthetic (vectors, poses) over a regular grid in the pose space.

    Each cell's fingerprint is a sum of sin/cos of pose-axis values at
    increasing frequencies -- smooth but discriminative.

    Returns
    -------
    vectors : (N, d_in) float32
    poses   : (N, P)    float32   with N = grid_size ** P
    """
    rng = np.random.default_rng(seed)
    ranges = pose_space.axis_ranges
    P = pose_space.dim

    # Per-axis grid samples: low inclusive, high exclusive (so angular axes wrap cleanly).
    axes = [np.linspace(low, high, grid_size, endpoint=False, dtype=np.float32)
            for (low, high) in ranges]
    mesh = np.meshgrid(*axes, indexing='ij')
    poses = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)
    N = poses.shape[0]

    # Frequency vector per axis, drawn from a fixed seed so the map is reproducible
    # but unique across runs (jitter so different axes don't alias).
    base_freqs = (np.arange(d_in, dtype=np.float32) + 1.0) * 2.0
    axis_phases = rng.uniform(0.0, 2 * np.pi, size=(P, d_in)).astype(np.float32)

    vecs = np.zeros((N, d_in), dtype=np.float32)
    for ax in range(P):
        # Scale frequencies so the variation over [low, high) is consistent.
        low, high = ranges[ax]
        span = high - low
        freq = base_freqs / span
        # Add both sin and cos contributions so wrap behavior is preserved on angular axes.
        vecs += np.sin(freq * poses[:, ax:ax+1] + axis_phases[ax])
        vecs += np.cos(freq * poses[:, ax:ax+1] + axis_phases[ax])
    vecs /= P  # keep magnitudes roughly stable as P grows
    return vecs.astype(np.float32), poses


def save_map(path_prefix: str, vectors: np.ndarray, poses: np.ndarray) -> None:
    """Write vectors and poses next to each other on disk.

    Produces `<prefix>_vectors.npy` and `<prefix>_poses.npy`.
    """
    np.save(path_prefix + "_vectors.npy", np.asarray(vectors, dtype=np.float32))
    np.save(path_prefix + "_poses.npy", np.asarray(poses, dtype=np.float32))


def load_map(vectors_path: str, poses_path: str):
    """Read vectors and poses from `.npy` files. Both coerced to float32.

    Raises
    ------
    ValueError
        if the two files report different N.
    """
    vectors = np.load(vectors_path).astype(np.float32, copy=False)
    poses = np.load(poses_path).astype(np.float32, copy=False)
    if vectors.shape[0] != poses.shape[0]:
        raise ValueError(
            f"vectors and poses disagree on N: "
            f"{vectors.shape[0]} vs {poses.shape[0]}")
    return vectors, poses
