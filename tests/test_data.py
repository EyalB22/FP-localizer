"""Tests for data.make_synthetic_map, load_map, save_map."""

import os
import tempfile
import unittest
import numpy as np

from fp_localizer.pose_space import EuclideanPose, AnglePose, TWO_PI
from fp_localizer.data import make_synthetic_map, load_map, save_map


class TestMakeSyntheticMap(unittest.TestCase):
    def test_shapes(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=20, d_in=8, seed=0)
        self.assertEqual(vecs.shape, (400, 8))
        self.assertEqual(poses.shape, (400, 2))

    def test_dtype_float32(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=4, seed=0)
        self.assertEqual(vecs.dtype, np.float32)
        self.assertEqual(poses.dtype, np.float32)

    def test_euclidean_range(self):
        ps = EuclideanPose(2)
        _, poses = make_synthetic_map(ps, grid_size=10, d_in=4, seed=0)
        self.assertGreaterEqual(poses.min(), 0.0)
        self.assertLessEqual(poses.max(), 1.0)

    def test_angle_range(self):
        """Pose-space swap regression: AnglePose should yield poses in [0, 2pi)."""
        ps = AnglePose(2)
        _, poses = make_synthetic_map(ps, grid_size=10, d_in=4, seed=0)
        self.assertGreaterEqual(poses.min(), 0.0)
        self.assertLess(poses.max(), TWO_PI)

    def test_determinism(self):
        ps = AnglePose(2)
        v1, p1 = make_synthetic_map(ps, grid_size=8, d_in=4, seed=42)
        v2, p2 = make_synthetic_map(ps, grid_size=8, d_in=4, seed=42)
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_array_equal(p1, p2)

    def test_grid_covers_axis_ranges(self):
        """Grid should span each axis from its low to its high range."""
        ps = AnglePose(2)
        _, poses = make_synthetic_map(ps, grid_size=5, d_in=4, seed=0)
        for axis in range(2):
            self.assertAlmostEqual(poses[:, axis].min(), 0.0, places=4)
            # high is 2pi exclusive — the largest sample should be close to but below 2pi
            self.assertLess(poses[:, axis].max(), TWO_PI)
            self.assertGreater(poses[:, axis].max(), TWO_PI * 0.7)


class TestSaveLoadMap(unittest.TestCase):
    def test_roundtrip(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=5, d_in=4, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "map")
            save_map(prefix, vecs, poses)
            vecs2, poses2 = load_map(prefix + "_vectors.npy", prefix + "_poses.npy")
            np.testing.assert_array_equal(vecs, vecs2)
            np.testing.assert_array_equal(poses, poses2)

    def test_load_coerces_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            vp = os.path.join(tmp, "v.npy")
            pp = os.path.join(tmp, "p.npy")
            np.save(vp, np.random.randn(10, 5).astype(np.float64))
            np.save(pp, np.random.randn(10, 2).astype(np.float64))
            v, p = load_map(vp, pp)
            self.assertEqual(v.dtype, np.float32)
            self.assertEqual(p.dtype, np.float32)

    def test_load_mismatched_N_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            vp = os.path.join(tmp, "v.npy")
            pp = os.path.join(tmp, "p.npy")
            np.save(vp, np.random.randn(10, 5).astype(np.float32))
            np.save(pp, np.random.randn(11, 2).astype(np.float32))   # off by one
            with self.assertRaises(ValueError):
                load_map(vp, pp)


if __name__ == "__main__":
    unittest.main()
