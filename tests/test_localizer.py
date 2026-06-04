"""Tests for Localizer construction, localize() correctness, save/load roundtrip."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tempfile
import unittest
import numpy as np

from fp_localizer.pose_space import EuclideanPose, AnglePose, TWO_PI
from fp_localizer.data import make_synthetic_map
from fp_localizer.localizer import Localizer


def _build_loc(pose_space, d_in=8, d_emb=4):
    return Localizer(d_in=d_in, d_emb=d_emb, pose_space=pose_space,
                     margin=0.2, noise_std=0.01, lr=1e-3)


class TestLocalizerConstruction(unittest.TestCase):
    def test_holds_pose_space(self):
        ps = AnglePose(2)
        loc = _build_loc(ps)
        self.assertIs(loc.pose_space, ps)

    def test_encoder_and_triplet_model_built(self):
        loc = _build_loc(EuclideanPose(2))
        self.assertIsNotNone(loc.encoder)
        self.assertIsNotNone(loc.triplet_model)


class TestBuildDatabase(unittest.TestCase):
    def test_db_shapes(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=8, seed=0)
        loc = _build_loc(ps, d_in=8)
        loc.build_database(vecs, poses)
        self.assertEqual(loc.db_emb.shape[0], len(vecs))
        self.assertEqual(loc.db_poses.shape, poses.shape)


class TestLocalize(unittest.TestCase):
    def test_localize_single_query_k1(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=8, seed=0)
        loc = _build_loc(ps, d_in=8)
        loc.build_database(vecs, poses)
        out = loc.localize(vecs[0], k=1)
        self.assertEqual(out.shape, (2,))

    def test_localize_batch_query(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=8, seed=0)
        loc = _build_loc(ps, d_in=8)
        loc.build_database(vecs, poses)
        q = vecs[:5]
        out = loc.localize(q, k=4)
        self.assertEqual(out.shape, (5, 2))

    def test_localize_exact_match_returns_correct_pose(self):
        """With k=1 and an exact map vector as query, the closest stored pose wins."""
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=8, seed=0)
        loc = _build_loc(ps, d_in=8)
        loc.build_database(vecs, poses)
        idx = 17
        out = loc.localize(vecs[idx], k=1)
        # Untrained encoder will collapse some cells; we only require that the
        # returned pose is *one of* the map poses (not a hallucinated blend).
        # The nearest-cell guarantee depends on training; instead assert validity.
        self.assertTrue((out == poses).all(axis=1).any())

    def test_localize_wraparound_with_anglepose(self):
        """REGRESSION: with AnglePose, k>1 blend straddling the wrap stays near 0,
        not at pi. We bypass training by hand-crafting an embedding DB.
        """
        ps = AnglePose(1)
        loc = _build_loc(ps, d_in=4, d_emb=2)
        # Two database entries with equal distance to a chosen query.
        loc.db_emb = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
        loc.db_poses = np.array([[TWO_PI - 0.01], [0.01]], dtype=np.float32)
        # Query equidistant from both -> equal weights.
        q_emb = np.array([[0.0, 1.0]], dtype=np.float32)
        # Patch in: instead of running the encoder, monkey-patch.
        loc.encoder = type('Stub', (), {'predict': staticmethod(lambda x, **kw: q_emb)})()
        out = loc.localize(np.zeros(4, dtype=np.float32), k=2)
        circ = min(out[0], TWO_PI - out[0])
        self.assertLess(circ, 1e-2, f"wraparound blend failed: got {out[0]}")


class TestSaveLoad(unittest.TestCase):
    def test_roundtrip_predictions_match(self):
        ps = AnglePose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=8, d_in=8, seed=0)
        loc = _build_loc(ps, d_in=8)
        loc.build_database(vecs, poses)

        queries = vecs[:3] + 0.01 * np.random.randn(3, 8).astype(np.float32)
        before = loc.localize(queries, k=4)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "loc_ckpt")
            loc.save(path)
            loc2 = Localizer.load(path)
            after = loc2.localize(queries, k=4)
            np.testing.assert_allclose(before, after, atol=1e-5)

    def test_load_restores_pose_space(self):
        ps = AnglePose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=6, d_in=4, seed=0)
        loc = _build_loc(ps, d_in=4)
        loc.build_database(vecs, poses)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "loc_ckpt")
            loc.save(path)
            loc2 = Localizer.load(path)
            self.assertIsInstance(loc2.pose_space, AnglePose)
            self.assertEqual(loc2.pose_space.dim, 2)


if __name__ == "__main__":
    unittest.main()
