"""Tests for triplet.build_triplet_model, triplet_loss, TripletGenerator."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import unittest
import numpy as np
import tensorflow as tf

from fp_localizer.encoder import build_encoder
from fp_localizer.pose_space import AnglePose, EuclideanPose, TWO_PI
from fp_localizer.triplet import (
    build_triplet_model, triplet_loss, TripletGenerator,
    NeighborPositiveGenerator,
)


class TestBuildTripletModel(unittest.TestCase):
    def test_output_shape(self):
        enc = build_encoder(d_in=8, d_emb=4)
        tm = build_triplet_model(enc)
        a = np.random.randn(3, 8).astype(np.float32)
        p = np.random.randn(3, 8).astype(np.float32)
        n = np.random.randn(3, 8).astype(np.float32)
        out = tm([a, p, n]).numpy()
        self.assertEqual(out.shape, (3, 3, 4))   # (batch, triplet, d_emb)

    def test_shared_weights(self):
        """Same input through the three branches must produce the same embedding."""
        enc = build_encoder(d_in=8, d_emb=4)
        tm = build_triplet_model(enc)
        v = np.random.randn(2, 8).astype(np.float32)
        out = tm([v, v, v]).numpy()
        np.testing.assert_allclose(out[:, 0], out[:, 1], atol=1e-6)
        np.testing.assert_allclose(out[:, 0], out[:, 2], atol=1e-6)


class TestTripletLoss(unittest.TestCase):
    def test_zero_when_negative_far(self):
        """If anchor==positive and negative is far, loss is 0 (margin satisfied)."""
        margin = 0.2
        loss_fn = triplet_loss(margin)
        # Build embeddings shape (B=2, 3, D=2)
        a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        p = a.copy()
        n = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)   # d_an = 2
        e = np.stack([a, p, n], axis=1)
        loss = float(loss_fn(None, tf.constant(e)).numpy())
        self.assertAlmostEqual(loss, 0.0)

    def test_positive_when_negative_close(self):
        margin = 0.2
        loss_fn = triplet_loss(margin)
        a = np.array([[1.0, 0.0]], dtype=np.float32)
        p = a.copy()
        n = np.array([[1.0, 0.05]], dtype=np.float32)  # very close negative
        e = np.stack([a, p, n], axis=1)
        loss = float(loss_fn(None, tf.constant(e)).numpy())
        # d_ap = 0, d_an = 0.0025, loss = max(0 - 0.0025 + 0.2, 0) = 0.1975
        self.assertAlmostEqual(loss, 0.1975, places=4)

    def test_known_value(self):
        loss_fn = triplet_loss(margin=0.5)
        a = np.array([[0.0, 0.0]], dtype=np.float32)
        p = np.array([[1.0, 0.0]], dtype=np.float32)   # d_ap = 1
        n = np.array([[2.0, 0.0]], dtype=np.float32)   # d_an = 4
        e = np.stack([a, p, n], axis=1)
        # loss = max(1 - 4 + 0.5, 0) = 0
        loss = float(loss_fn(None, tf.constant(e)).numpy())
        self.assertAlmostEqual(loss, 0.0)


class TestTripletGenerator(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.N = 50
        self.D = 6
        self.vecs = rng.standard_normal((self.N, self.D)).astype(np.float32)
        self.poses = rng.standard_normal((self.N, 2)).astype(np.float32)

    def test_length_matches_steps(self):
        gen = TripletGenerator(self.vecs, self.poses, batch_size=4,
                               noise_std=0.01, steps_per_epoch=17)
        self.assertEqual(len(gen), 17)

    def test_shapes(self):
        B = 8
        gen = TripletGenerator(self.vecs, self.poses, batch_size=B,
                               noise_std=0.01, steps_per_epoch=3)
        (a, p, n), y = gen[0]
        self.assertEqual(a.shape, (B, self.D))
        self.assertEqual(p.shape, (B, self.D))
        self.assertEqual(n.shape, (B, self.D))
        self.assertEqual(y.shape, (B,))

    def test_positives_near_anchors(self):
        """With small noise, positives stay close to anchors."""
        B = 32
        noise = 0.01
        gen = TripletGenerator(self.vecs, self.poses, batch_size=B,
                               noise_std=noise, steps_per_epoch=1)
        (a, p, _), _ = gen[0]
        diffs = np.linalg.norm(p - a, axis=-1)
        # With noise_std=0.01 and D=6 axes, expected ||noise|| ~ sqrt(D)*0.01 ~ 0.024
        self.assertLess(diffs.mean(), 0.1)

    def test_dtype_float32(self):
        gen = TripletGenerator(self.vecs, self.poses, batch_size=4,
                               noise_std=0.01, steps_per_epoch=1)
        (a, p, n), y = gen[0]
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(p.dtype, np.float32)
        self.assertEqual(n.dtype, np.float32)
        self.assertEqual(y.dtype, np.float32)

    def test_hook_make_positives_is_overridable(self):
        """Subclass can override the positive-sampling hook."""
        sentinel = np.full((4, self.D), 7.0, dtype=np.float32)

        class ConstantPositiveGen(TripletGenerator):
            def make_positives(self, anchor_idx, anchor_vecs):
                return sentinel.copy()

        gen = ConstantPositiveGen(self.vecs, self.poses, batch_size=4,
                                  noise_std=0.01, steps_per_epoch=1)
        (_, p, _), _ = gen[0]
        np.testing.assert_array_equal(p, sentinel)

    def test_hook_make_negatives_is_overridable(self):
        sentinel = np.full((4, self.D), -3.0, dtype=np.float32)

        class ConstantNegativeGen(TripletGenerator):
            def make_negatives(self, anchor_idx, anchor_vecs):
                return sentinel.copy()

        gen = ConstantNegativeGen(self.vecs, self.poses, batch_size=4,
                                  noise_std=0.01, steps_per_epoch=1)
        (_, _, n), _ = gen[0]
        np.testing.assert_array_equal(n, sentinel)


class TestNeighborPositiveGenerator(unittest.TestCase):
    """The neighbor-positive sampling generator.

    Builds a (N, k) neighbor table using the pose-space distance metric, then
    overrides make_positives to sometimes draw the positive from a spatial
    neighbor's vector + noise instead of the anchor's own vector + noise.
    """

    def setUp(self):
        # Small Euclidean grid on a 6x6 mesh in [0, 1)^2 -> 36 cells.
        self.ps = EuclideanPose(2)
        xs = np.linspace(0, 1, 6, endpoint=False, dtype=np.float32)
        ys = np.linspace(0, 1, 6, endpoint=False, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        self.poses = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
        self.N = len(self.poses)
        # Cells get vectors that are simple functions of pose, so we can detect
        # which cell a positive came from by inspecting the vector.
        rng = np.random.default_rng(0)
        self.D = 8
        self.vecs = rng.standard_normal((self.N, self.D)).astype(np.float32)

    def test_neighbor_table_shape(self):
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=4, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.5, seed=0)
        self.assertEqual(gen._neighbors.shape, (self.N, 4))

    def test_neighbors_exclude_self(self):
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=4, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.5, seed=0)
        for i in range(self.N):
            self.assertNotIn(i, gen._neighbors[i],
                             f"cell {i} listed itself as a neighbor")

    def test_neighbors_are_actually_nearest(self):
        """For a regular grid each interior cell's 4 nearest are its rook-move neighbors."""
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=4, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.5, seed=0)
        # Cell at grid (2, 2) is index 2*6 + 2 = 14. Its 4-NN by Euclidean distance
        # on a regular grid (with the chosen spacing) are the four rook moves:
        # (1,2)=8, (3,2)=20, (2,1)=13, (2,3)=15.
        expected = {8, 13, 15, 20}
        got = set(int(x) for x in gen._neighbors[14])
        self.assertEqual(got, expected)

    def test_neighbors_handle_wraparound_for_anglepose(self):
        """REGRESSION: AnglePose neighbors must wrap. Cell at angle 0 should
        consider 2pi-eps as a neighbor."""
        ps = AnglePose(1)
        # 8 angles around the circle, starting at 0
        poses = np.linspace(0, TWO_PI, 8, endpoint=False,
                            dtype=np.float32).reshape(-1, 1)
        vecs = np.random.RandomState(0).randn(8, 4).astype(np.float32)
        gen = NeighborPositiveGenerator(
            vecs, poses, pose_space=ps,
            batch_size=2, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=2, p_neighbor=0.5, seed=0)
        # Cell 0 is at angle 0. Its two nearest are cells 1 (2pi/8) and 7 (2pi - 2pi/8).
        got = set(int(x) for x in gen._neighbors[0])
        self.assertEqual(got, {1, 7})

    def test_p_neighbor_zero_means_same_cell_only(self):
        """With p_neighbor=0, positives must come from the anchor itself."""
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=64, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.0, seed=0)
        # noise_std=0 means positive vector should exactly equal anchor vector.
        (a, p, _), _ = gen[0]
        np.testing.assert_array_equal(a, p)

    def test_p_neighbor_one_means_always_neighbor(self):
        """With p_neighbor=1, positives must NEVER equal the anchor's own vector."""
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=64, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=1.0, seed=0)
        (a, p, _), _ = gen[0]
        # With unique random vectors and noise=0, no positive should match its anchor.
        same = np.all(a == p, axis=-1)
        self.assertFalse(same.any(),
                         "some positives equal anchors when p_neighbor=1")

    def test_p_neighbor_mixed_yields_some_of_each(self):
        """With p_neighbor=0.5 over a large batch we should see both kinds."""
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=512, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.5, seed=0)
        (a, p, _), _ = gen[0]
        same = np.all(a == p, axis=-1)
        # Roughly half should be same-cell, half neighbor-cell.
        frac_same = float(same.mean())
        self.assertGreater(frac_same, 0.30)
        self.assertLess(frac_same, 0.70)

    def test_shapes_match_parent(self):
        B = 16
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=B, noise_std=0.05, steps_per_epoch=3,
            n_neighbors=4, p_neighbor=0.5, seed=0)
        self.assertEqual(len(gen), 3)
        (a, p, n), y = gen[0]
        self.assertEqual(a.shape, (B, self.D))
        self.assertEqual(p.shape, (B, self.D))
        self.assertEqual(n.shape, (B, self.D))
        self.assertEqual(y.shape, (B,))

    def test_determinism(self):
        g1 = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=16, noise_std=0.05, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.5, seed=42)
        g2 = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=16, noise_std=0.05, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=0.5, seed=42)
        (a1, p1, n1), _ = g1[0]
        (a2, p2, n2), _ = g2[0]
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(n1, n2)

    def test_neighbor_positives_are_from_neighbor_list(self):
        """The neighbor source must come from the precomputed neighbor table,
        not a random other cell."""
        gen = NeighborPositiveGenerator(
            self.vecs, self.poses, pose_space=self.ps,
            batch_size=256, noise_std=0.0, steps_per_epoch=1,
            n_neighbors=4, p_neighbor=1.0, seed=0)
        # noise=0 -> positive vector equals some cell's vector exactly.
        (a, p, _), _ = gen[0]
        # For each (anchor, positive) pair, the positive must be the vector of
        # some cell in the anchor's neighbor list.
        for b in range(p.shape[0]):
            anchor_match = np.all(self.vecs == a[b], axis=1).nonzero()[0]
            self.assertEqual(len(anchor_match), 1)
            anchor_cell = int(anchor_match[0])
            positive_match = np.all(self.vecs == p[b], axis=1).nonzero()[0]
            self.assertEqual(len(positive_match), 1)
            positive_cell = int(positive_match[0])
            self.assertIn(positive_cell, gen._neighbors[anchor_cell],
                          f"positive cell {positive_cell} not in neighbors of "
                          f"anchor cell {anchor_cell}: {gen._neighbors[anchor_cell]}")


if __name__ == "__main__":
    unittest.main()
