"""
Siamese network for pose localization from quantity vectors (TensorFlow / Keras).

The map M is used only to:
  1. Generate (vector, pose) training pairs sampled by the TripletGenerator
  2. Build the embedding database offline after training
The encoder itself only ever sees individual vectors v of shape (d_in,).

Requirements: tensorflow >= 2.8, numpy
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ---------------------------------------------------------------------------
# 1. Encoder MLP
# ---------------------------------------------------------------------------

def build_encoder(d_in, d_emb=32):
    """MLP encoder g: vector in R^d_in -> L2-normalized embedding in R^d_emb."""
    inp = keras.Input(shape=(d_in,), name='vector')
    x = layers.Dense(128, activation='gelu')(inp)
    x = layers.Dense(128, activation='gelu')(x)
    x = layers.Dense(64, activation='gelu')(x)
    x = layers.Dense(d_emb)(x)
    out = layers.Lambda(
        lambda t: tf.math.l2_normalize(t, axis=-1),
        name='l2_normalize')(x)
    return keras.Model(inp, out, name='encoder')


# ---------------------------------------------------------------------------
# 2. Triplet model wrapper (applies shared encoder to anchor/positive/negative)
# ---------------------------------------------------------------------------

def build_triplet_model(encoder):
    d_in = encoder.input_shape[1]
    a_in = keras.Input(shape=(d_in,), name='anchor')
    p_in = keras.Input(shape=(d_in,), name='positive')
    n_in = keras.Input(shape=(d_in,), name='negative')
    a, p, n = encoder(a_in), encoder(p_in), encoder(n_in)
    out = layers.Lambda(lambda t: tf.stack(t, axis=1), name='stack')([a, p, n])
    return keras.Model([a_in, p_in, n_in], out, name='triplet_model')


# ---------------------------------------------------------------------------
# 3. Triplet margin loss
# ---------------------------------------------------------------------------

def triplet_loss(margin=0.2):
    """Triplet margin loss over embeddings of shape (batch, 3, d_emb)."""
    def loss_fn(_, e):
        a, p, n = e[:, 0], e[:, 1], e[:, 2]
        d_ap = tf.reduce_sum(tf.square(a - p), axis=-1)
        d_an = tf.reduce_sum(tf.square(a - n), axis=-1)
        return tf.reduce_mean(tf.maximum(d_ap - d_an + margin, 0.0))
    return loss_fn


# ---------------------------------------------------------------------------
# 4. Triplet sampler (uses the known map to generate training triplets)
# ---------------------------------------------------------------------------

class TripletGenerator(keras.utils.Sequence):
    """Samples (anchor, positive, negative) triplets from the known map.

    map_vectors : (N, d_in) - the lookup-table values
    map_poses   : (N, P)    - the pose for each cell (e.g. (x, y, theta))
    noise_std   : sensor noise level (calibrate to your real sensor)
    """
    def __init__(self, map_vectors, map_poses, batch_size=64,
                 noise_std=0.05, steps_per_epoch=500):
        self.vecs = np.asarray(map_vectors, dtype=np.float32)
        self.poses = np.asarray(map_poses, dtype=np.float32)
        self.N = len(self.vecs)
        self.B = batch_size
        self.noise_std = noise_std
        self.steps = steps_per_epoch

    def __len__(self):
        return self.steps

    def __getitem__(self, _):
        a_idx = np.random.randint(0, self.N, size=self.B)
        n_idx = np.random.randint(0, self.N, size=self.B)
        anchors = self.vecs[a_idx]
        noise = lambda shape: self.noise_std * np.random.randn(*shape).astype(np.float32)
        positives = anchors + noise(anchors.shape)
        negatives = self.vecs[n_idx] + noise(anchors.shape)
        return (anchors, positives, negatives), np.zeros(self.B, dtype=np.float32)


# ---------------------------------------------------------------------------
# 5. End-to-end localizer: encoder + embedding DB + nearest-neighbor lookup
# ---------------------------------------------------------------------------

class Localizer:
    def __init__(self, d_in, d_emb=32, margin=0.2, noise_std=0.05, lr=1e-3):
        self.encoder = build_encoder(d_in, d_emb)
        self.triplet_model = build_triplet_model(self.encoder)
        self.triplet_model.compile(
            optimizer=keras.optimizers.Adam(lr),
            loss=triplet_loss(margin))
        self.noise_std = noise_std
        self.db_emb = None
        self.db_poses = None

    def fit(self, map_vectors, map_poses, epochs=50, batch_size=64,
            steps_per_epoch=500):
        gen = TripletGenerator(map_vectors, map_poses, batch_size,
                               self.noise_std, steps_per_epoch)
        return self.triplet_model.fit(gen, epochs=epochs, verbose=1)

    def build_database(self, map_vectors, map_poses, batch_size=512):
        self.db_emb = self.encoder.predict(
            np.asarray(map_vectors, dtype=np.float32),
            batch_size=batch_size, verbose=0)
        self.db_poses = np.asarray(map_poses)

    def localize(self, query, k=1):
        """Estimate pose for one observation (1-D) or a batch (2-D)."""
        q = np.atleast_2d(query).astype(np.float32)
        e = self.encoder.predict(q, verbose=0)                 # (B, d_emb)
        d2 = ((self.db_emb[None] - e[:, None]) ** 2).sum(-1)   # (B, N)
        if k == 1:
            poses = self.db_poses[d2.argmin(axis=1)]
        else:
            idx = np.argpartition(d2, k, axis=1)[:, :k]
            w = np.exp(-np.take_along_axis(d2, idx, axis=1))
            w /= w.sum(axis=1, keepdims=True)
            poses = (self.db_poses[idx] * w[..., None]).sum(axis=1)
        return poses[0] if poses.shape[0] == 1 else poses


# ---------------------------------------------------------------------------
# 6. Example with a synthetic smooth map.
#    Replace map_vectors / map_poses with your actual lookup table.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(0)

    # Synthetic 100x100 grid + smooth sinusoidal lookup table
    grid, d_in = 100, 32
    xs, ys = np.meshgrid(np.linspace(0, 1, grid), np.linspace(0, 1, grid))
    map_poses = np.stack([xs.ravel(), ys.ravel()], axis=1)
    freqs = (np.arange(d_in) + 1) * 2.0
    map_vectors = (np.sin(freqs * map_poses[:, 0:1]) +
                   np.cos(freqs * map_poses[:, 1:2])).astype(np.float32)

    # Train
    loc = Localizer(d_in=d_in, d_emb=32, margin=0.2, noise_std=0.05)
    loc.fit(map_vectors, map_poses, epochs=10, steps_per_epoch=200)

    # Build embedding database (offline, once)
    loc.build_database(map_vectors, map_poses)

    # Inference: noisy observation -> estimated pose
    idx = np.random.randint(0, len(map_vectors))
    query = map_vectors[idx] + 0.05 * np.random.randn(d_in).astype(np.float32)
    est = loc.localize(query, k=4)
    print(f"True pose:      {map_poses[idx]}")
    print(f"Estimated pose: {est}")
    print(f"Position error: {np.linalg.norm(map_poses[idx] - est):.4f}")