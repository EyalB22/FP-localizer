"""
End-to-end localizer: encoder + embedding database + pose-space-aware NN lookup.

The PoseSpace argument is the master switch for pose semantics. Everything that
touches a pose value -- the k>1 blend, the validation distance metric -- goes
through it.

Save/load persists the encoder, the embedding database, and the PoseSpace, so
predict.py can restore the full model without re-running training.
"""

import json
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

from fp_localizer.encoder import build_encoder
from fp_localizer.triplet import (
    build_triplet_model, triplet_loss,
    TripletGenerator, NeighborPositiveGenerator,
)
from fp_localizer.pose_space import PoseSpace


class Localizer:
    def __init__(self, d_in, d_emb, pose_space,
                 margin=0.2, noise_std=0.05, lr=1e-3,
                 hidden=(128, 128, 64), activation='gelu',
                 k_blend_temperature=1.0):
        self.d_in = int(d_in)
        self.d_emb = int(d_emb)
        self.pose_space = pose_space
        self.margin = float(margin)
        self.noise_std = float(noise_std)
        self.lr = float(lr)
        self.hidden = tuple(hidden)
        self.activation = activation
        self.tau = float(k_blend_temperature)

        self.encoder = build_encoder(d_in=self.d_in, d_emb=self.d_emb,
                                     hidden=self.hidden, activation=self.activation)
        self.triplet_model = build_triplet_model(self.encoder)
        self.triplet_model.compile(
            optimizer=keras.optimizers.Adam(self.lr),
            loss=triplet_loss(self.margin))

        self.db_emb = None
        self.db_poses = None

    # ---- training ---------------------------------------------------------

    def fit(self, map_vectors, map_poses, epochs=50, batch_size=64,
            steps_per_epoch=500, callbacks=None, seed=None,
            use_neighbor_positives=False, n_neighbors=8, p_neighbor=0.5):
        """Fit the encoder via triplet learning.

        Parameters
        ----------
        use_neighbor_positives : bool
            If True, use `NeighborPositiveGenerator` so a fraction of positives
            come from spatial neighbors (encourages embedding smoothness).
            If False, use the plain `TripletGenerator` (same-cell + noise).
        n_neighbors, p_neighbor : int, float
            Only used when `use_neighbor_positives=True`.
        """
        if use_neighbor_positives:
            gen = NeighborPositiveGenerator(
                map_vectors, map_poses, pose_space=self.pose_space,
                batch_size=batch_size, noise_std=self.noise_std,
                steps_per_epoch=steps_per_epoch,
                n_neighbors=n_neighbors, p_neighbor=p_neighbor, seed=seed)
        else:
            gen = TripletGenerator(
                map_vectors, map_poses,
                batch_size=batch_size, noise_std=self.noise_std,
                steps_per_epoch=steps_per_epoch, seed=seed)
        return self.triplet_model.fit(
            gen, epochs=epochs, verbose=1,
            callbacks=callbacks or [])

    # ---- database ---------------------------------------------------------

    def build_database(self, map_vectors, map_poses, batch_size=512):
        self.db_emb = self.encoder.predict(
            np.asarray(map_vectors, dtype=np.float32),
            batch_size=batch_size, verbose=0)
        self.db_poses = np.asarray(map_poses, dtype=np.float32)

    # ---- inference --------------------------------------------------------

    def localize(self, query, k=1):
        """Estimate pose for one observation (1-D) or a batch (2-D)."""
        if self.db_emb is None or self.db_poses is None:
            raise RuntimeError("localize() called before build_database()")

        q = np.atleast_2d(np.asarray(query, dtype=np.float32))
        e = self.encoder.predict(q, verbose=0)                      # (B, d_emb)
        d2 = ((self.db_emb[None] - e[:, None]) ** 2).sum(-1)         # (B, N)

        N = self.db_emb.shape[0]
        k = min(int(k), N)
        if k == 1:
            idx = d2.argmin(axis=1)
            poses = self.db_poses[idx]
        else:
            if k < N:
                idx = np.argpartition(d2, k - 1, axis=1)[:, :k]      # (B, k)
            else:
                idx = np.broadcast_to(np.arange(N), (d2.shape[0], N)).copy()
            top_d2 = np.take_along_axis(d2, idx, axis=1)             # (B, k)
            # Subtract per-row min for numerical stability, then exp(-d2/tau).
            top_d2 = top_d2 - top_d2.min(axis=1, keepdims=True)
            w = np.exp(-top_d2 / self.tau)
            w = w / w.sum(axis=1, keepdims=True)                     # (B, k)
            top_poses = self.db_poses[idx]                           # (B, k, P)
            poses = self.pose_space.weighted_mean(top_poses, w)      # (B, P)

        return poses[0] if poses.shape[0] == 1 else poses

    # ---- save / load ------------------------------------------------------

    def save(self, path_prefix: str) -> None:
        """Persist encoder weights, database, pose space, and config.

        Writes three files:
          <prefix>_encoder.weights.h5  (Keras weights only -- no Lambda serialization)
          <prefix>_database.npz        (only if a database has been built)
          <prefix>_config.json         (architecture + hyperparams + pose space)
        """
        self.encoder.save_weights(path_prefix + "_encoder.weights.h5")
        if self.db_emb is not None and self.db_poses is not None:
            np.savez(path_prefix + "_database.npz",
                     db_emb=self.db_emb, db_poses=self.db_poses)
        config = {
            "d_in": self.d_in,
            "d_emb": self.d_emb,
            "margin": self.margin,
            "noise_std": self.noise_std,
            "lr": self.lr,
            "hidden": list(self.hidden),
            "activation": self.activation,
            "k_blend_temperature": self.tau,
            "pose_space": self.pose_space.serialize(),
        }
        with open(path_prefix + "_config.json", "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path_prefix: str) -> "Localizer":
        with open(path_prefix + "_config.json", "r") as f:
            config = json.load(f)
        pose_space = PoseSpace.deserialize(config["pose_space"])
        loc = cls(
            d_in=config["d_in"],
            d_emb=config["d_emb"],
            pose_space=pose_space,
            margin=config["margin"],
            noise_std=config["noise_std"],
            lr=config["lr"],
            hidden=tuple(config["hidden"]),
            activation=config["activation"],
            k_blend_temperature=config["k_blend_temperature"],
        )
        loc.encoder.load_weights(path_prefix + "_encoder.weights.h5")

        db_path = path_prefix + "_database.npz"
        if os.path.exists(db_path):
            db = np.load(db_path)
            loc.db_emb = db["db_emb"]
            loc.db_poses = db["db_poses"]
        return loc
