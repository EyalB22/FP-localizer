"""
Triplet model wrapper, margin loss, and a sampling generator.

The generator exposes three hooks (sample_anchors, make_positives, make_negatives)
so that future subclasses can implement hard negative mining or neighbor-based
positive sampling without touching the rest of the pipeline.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_triplet_model(encoder):
    """Wrap a shared encoder over (anchor, positive, negative).

    Output is the (B, 3, d_emb) stack the triplet loss expects.
    """
    d_in = encoder.input_shape[1]
    a_in = keras.Input(shape=(d_in,), name='anchor')
    p_in = keras.Input(shape=(d_in,), name='positive')
    n_in = keras.Input(shape=(d_in,), name='negative')
    a, p, n = encoder(a_in), encoder(p_in), encoder(n_in)
    out = layers.Lambda(lambda t: tf.stack(t, axis=1), name='stack')([a, p, n])
    return keras.Model([a_in, p_in, n_in], out, name='triplet_model')


def triplet_loss(margin=0.2):
    """Standard triplet margin loss over embeddings of shape (batch, 3, d_emb)."""
    def loss_fn(_, e):
        a, p, n = e[:, 0], e[:, 1], e[:, 2]
        d_ap = tf.reduce_sum(tf.square(a - p), axis=-1)
        d_an = tf.reduce_sum(tf.square(a - n), axis=-1)
        return tf.reduce_mean(tf.maximum(d_ap - d_an + margin, 0.0))
    return loss_fn


class TripletGenerator(keras.utils.Sequence):
    """Samples (anchor, positive, negative) triplets from the known map.

    Subclass to change sampling:
      - sample_anchors(batch_size) -> indices
      - make_positives(anchor_idx, anchor_vecs) -> positives
      - make_negatives(anchor_idx, anchor_vecs) -> negatives

    map_vectors : (N, d_in) lookup-table values
    map_poses   : (N, P)    pose per cell (kept for parity / future hooks)
    noise_std   : sensor noise level
    """

    def __init__(self, map_vectors, map_poses, batch_size=64,
                 noise_std=0.05, steps_per_epoch=500, seed=None):
        super().__init__()
        self.vecs = np.asarray(map_vectors, dtype=np.float32)
        self.poses = np.asarray(map_poses, dtype=np.float32)
        self.N = len(self.vecs)
        self.B = batch_size
        self.noise_std = float(noise_std)
        self.steps = int(steps_per_epoch)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.steps

    def _noise(self, shape):
        return (self.noise_std * self.rng.standard_normal(shape)).astype(np.float32)

    def sample_anchors(self, batch_size):
        return self.rng.integers(0, self.N, size=batch_size)

    def make_positives(self, anchor_idx, anchor_vecs):
        return anchor_vecs + self._noise(anchor_vecs.shape)

    def make_negatives(self, anchor_idx, anchor_vecs):
        n_idx = self.rng.integers(0, self.N, size=len(anchor_idx))
        return self.vecs[n_idx] + self._noise(anchor_vecs.shape)

    def __getitem__(self, _):
        a_idx = self.sample_anchors(self.B)
        anchors = self.vecs[a_idx]
        positives = self.make_positives(a_idx, anchors)
        negatives = self.make_negatives(a_idx, anchors)
        return ((anchors.astype(np.float32),
                 positives.astype(np.float32),
                 negatives.astype(np.float32)),
                np.zeros(self.B, dtype=np.float32))


class NeighborPositiveGenerator(TripletGenerator):
    """Triplet generator with neighbor-based positive sampling.

    With probability `p_neighbor`, the positive for a given anchor is drawn
    from one of the anchor's `n_neighbors` nearest cells in pose space
    (using the supplied PoseSpace's distance metric, so wraparound is handled
    automatically for AnglePose). With probability `1 - p_neighbor` the
    positive is the anchor's own vector, matching the parent class behavior.

    Setting `p_neighbor = 0` recovers the parent generator's distribution.
    Setting `p_neighbor = 1` makes every positive a neighbor.

    The negative branch is inherited unchanged.
    """

    def __init__(self, map_vectors, map_poses, pose_space,
                 batch_size=64, noise_std=0.05, steps_per_epoch=500,
                 n_neighbors=8, p_neighbor=0.5, seed=None):
        super().__init__(map_vectors, map_poses,
                         batch_size=batch_size, noise_std=noise_std,
                         steps_per_epoch=steps_per_epoch, seed=seed)
        self.pose_space = pose_space
        self.n_neighbors = min(int(n_neighbors), self.N - 1)
        self.p_neighbor = float(p_neighbor)
        self._neighbors = self._compute_neighbors()

    def _compute_neighbors(self) -> np.ndarray:
        """Return an (N, n_neighbors) int array of nearest-cell indices.

        Uses the pose space's own distance metric so wraparound is correct.
        """
        N = self.N
        P = self.poses.shape[1]
        A = np.broadcast_to(self.poses[:, None, :], (N, N, P))
        B = np.broadcast_to(self.poses[None, :, :], (N, N, P))
        D = self.pose_space.distance(A, B)            # (N, N)
        np.fill_diagonal(D, np.inf)                   # exclude self
        idx = np.argpartition(D, self.n_neighbors, axis=1)[:, :self.n_neighbors]
        return idx.astype(np.int32)

    def make_positives(self, anchor_idx, anchor_vecs):
        B = len(anchor_idx)
        use_neighbor = self.rng.random(B) < self.p_neighbor
        # For each anchor pick a random column from its neighbor row.
        neighbor_col = self.rng.integers(0, self.n_neighbors, size=B)
        neighbor_src = self._neighbors[anchor_idx, neighbor_col]
        source_idx = np.where(use_neighbor, neighbor_src, anchor_idx)
        return self.vecs[source_idx] + self._noise(anchor_vecs.shape)
