"""
Frozen held-out validation set + a Keras callback that evaluates the live
localizer at every epoch end and writes metrics into the Keras `logs` dict
so they flow into `history.history` automatically.

Metrics, per noise level `nl`:
  top1_acc_n<nl>        : fraction of queries whose nearest DB embedding is the true cell
  top<k>_acc_n<nl>      : fraction where the true cell is in the top k
  pose_err_mean_n<nl>   : mean pose distance (in pose_space metric)
  pose_err_median_n<nl> : median pose distance
"""

import numpy as np
import tensorflow as tf


def build_held_out_set(map_vectors, map_poses, K=2000,
                       noise_levels=(0.5, 1.0, 2.0),
                       base_noise_std=0.05,
                       seed=0):
    """Construct a fixed dict {noise_level: (queries, true_poses, true_cell_idx)}.

    Uses a single seeded RNG so the produced set is reproducible across
    training runs and across kernel restarts.
    """
    rng = np.random.default_rng(seed)
    map_vectors = np.asarray(map_vectors, dtype=np.float32)
    map_poses = np.asarray(map_poses, dtype=np.float32)
    N, D = map_vectors.shape

    cell_idx = rng.integers(0, N, size=K)
    base_noise = rng.standard_normal(size=(K, D)).astype(np.float32)

    out = {}
    for nl in noise_levels:
        noise = (nl * base_noise_std) * base_noise
        queries = map_vectors[cell_idx] + noise
        out[nl] = (queries.astype(np.float32),
                   map_poses[cell_idx].copy(),
                   cell_idx.copy())
    return out


class ValidationCallback(tf.keras.callbacks.Callback):
    """At epoch end, refresh the DB, run localize, and write metrics to logs.

    Parameters
    ----------
    localizer : Localizer
        Used for its encoder and pose_space. The callback writes to
        `localizer.db_emb` / `localizer.db_poses` so post-fit `localize` calls
        see the latest embeddings.
    held_out_set : dict
        Output of `build_held_out_set`.
    map_vectors : np.ndarray, optional
        Raw map vectors used to refresh the embedding database each epoch.
        If omitted, falls back to the database that was already built on the
        localizer at construction time (in which case the database is not
        re-encoded between epochs -- typically only useful for tests that
        don't call fit()).
    map_poses : np.ndarray, optional
        Companion poses for `map_vectors`. Defaults to localizer.db_poses.
    k_eval : int
        k passed to `localize` for the blended pose-error metric.
    """

    def __init__(self, localizer, held_out_set,
                 map_vectors=None, map_poses=None, k_eval=4):
        super().__init__()
        self.loc = localizer
        self.held = held_out_set
        self.k_eval = int(k_eval)
        self._map_vectors = (
            np.asarray(map_vectors, dtype=np.float32)
            if map_vectors is not None else None)
        self._map_poses = (
            np.asarray(map_poses, dtype=np.float32)
            if map_poses is not None else None)
        if self._map_vectors is None and self.loc.db_emb is None:
            raise RuntimeError(
                "ValidationCallback needs either map_vectors (preferred) or "
                "a pre-built database on the localizer.")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}

        # Refresh the embedding database with the current encoder weights.
        if self._map_vectors is not None:
            self.loc.db_emb = self.loc.encoder.predict(
                self._map_vectors, batch_size=512, verbose=0)
            if self._map_poses is not None:
                self.loc.db_poses = self._map_poses

        ps = self.loc.pose_space
        for nl, (queries, true_poses, true_idx) in self.held.items():
            q_emb = self.loc.encoder.predict(queries, batch_size=512, verbose=0)
            d2 = ((self.loc.db_emb[None] - q_emb[:, None]) ** 2).sum(-1)
            order = np.argsort(d2, axis=1)
            top1 = order[:, 0]
            topk = order[:, :self.k_eval]
            top1_acc = float((top1 == true_idx).mean())
            topk_acc = float((topk == true_idx[:, None]).any(axis=1).mean())

            predicted = self.loc.localize(queries, k=self.k_eval)
            errs = ps.distance(predicted, true_poses)
            logs[f"top1_acc_n{nl}"] = top1_acc
            logs[f"top{self.k_eval}_acc_n{nl}"] = topk_acc
            logs[f"pose_err_mean_n{nl}"] = float(np.mean(errs))
            logs[f"pose_err_median_n{nl}"] = float(np.median(errs))
