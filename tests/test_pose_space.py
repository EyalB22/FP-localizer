"""Tests for pose_space.PoseSpace, EuclideanPose, AnglePose."""

import unittest
import numpy as np

from fp_localizer.pose_space import EuclideanPose, AnglePose, PoseSpace, TWO_PI


class TestEuclideanPose(unittest.TestCase):
    def test_axis_ranges(self):
        ps = EuclideanPose(3)
        self.assertEqual(ps.dim, 3)
        self.assertEqual(ps.axis_ranges, [(0.0, 1.0)] * 3)

    def test_weighted_mean_unbatched(self):
        ps = EuclideanPose(2)
        poses = np.array([[0.0, 0.0], [1.0, 1.0]])
        weights = np.array([0.25, 0.75])
        out = ps.weighted_mean(poses, weights)
        np.testing.assert_allclose(out, [0.75, 0.75])

    def test_weighted_mean_batched(self):
        ps = EuclideanPose(2)
        poses = np.array([
            [[0.0, 0.0], [1.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0]],
        ])
        weights = np.array([[0.5, 0.5], [0.5, 0.5]])
        out = ps.weighted_mean(poses, weights)
        np.testing.assert_allclose(out, [[0.5, 0.5], [1.0, 1.0]])

    def test_distance(self):
        ps = EuclideanPose(2)
        d = ps.distance(np.array([0.0, 0.0]), np.array([3.0, 4.0]))
        self.assertAlmostEqual(float(d), 5.0)

    def test_distance_batched(self):
        ps = EuclideanPose(2)
        p1 = np.array([[0.0, 0.0], [1.0, 1.0]])
        p2 = np.array([[3.0, 4.0], [1.0, 1.0]])
        np.testing.assert_allclose(ps.distance(p1, p2), [5.0, 0.0])


class TestAnglePose(unittest.TestCase):
    """The wraparound case is the regression test for the core fix."""

    def test_axis_ranges(self):
        ps = AnglePose(2)
        self.assertEqual(ps.dim, 2)
        self.assertEqual(ps.axis_ranges, [(0.0, TWO_PI)] * 2)

    def test_weighted_mean_no_wrap(self):
        ps = AnglePose(1)
        poses = np.array([[1.0], [2.0]])
        weights = np.array([0.5, 0.5])
        out = ps.weighted_mean(poses, weights)
        np.testing.assert_allclose(out, [1.5], atol=1e-6)

    def test_weighted_mean_wraparound(self):
        """REGRESSION: average of values straddling 0 must land near 0, not pi."""
        ps = AnglePose(1)
        eps = 0.01
        poses = np.array([[TWO_PI - eps], [eps]])
        weights = np.array([0.5, 0.5])
        out = ps.weighted_mean(poses, weights)
        circ = min(out[0], TWO_PI - out[0])
        self.assertLess(circ, 1e-3)

    def test_weighted_mean_wraparound_2d(self):
        ps = AnglePose(2)
        eps = 0.05
        poses = np.array([[TWO_PI - eps, eps], [eps, TWO_PI - eps]])
        weights = np.array([0.5, 0.5])
        out = ps.weighted_mean(poses, weights)
        # Both axes should land near 0 (mod 2pi).
        for v in out:
            circ = min(v, TWO_PI - v)
            self.assertLess(circ, 1e-2)

    def test_weighted_mean_unequal_weights(self):
        ps = AnglePose(1)
        poses = np.array([[0.0], [np.pi]])
        # 90% mass on 0 -> result near 0
        out = ps.weighted_mean(poses, np.array([0.9, 0.1]))
        circ = min(out[0], TWO_PI - out[0])
        self.assertLess(circ, np.pi / 2)

    def test_weighted_mean_batched(self):
        ps = AnglePose(2)
        # Build (B=3, K=2, P=2) poses
        poses = np.zeros((3, 2, 2))
        poses[0] = [[0.1, 0.1], [0.3, 0.3]]
        poses[1] = [[TWO_PI - 0.1, 0.0], [0.1, 0.0]]   # wrap on axis 0
        poses[2] = [[1.0, 2.0], [1.0, 2.0]]
        weights = np.full((3, 2), 0.5)
        out = ps.weighted_mean(poses, weights)
        np.testing.assert_allclose(out[0], [0.2, 0.2], atol=1e-6)
        # batch 1 axis 0 should be near 0
        circ0 = min(out[1, 0], TWO_PI - out[1, 0])
        self.assertLess(circ0, 1e-3)
        # batch 2 identical poses -> same value out
        np.testing.assert_allclose(out[2], [1.0, 2.0], atol=1e-6)

    def test_distance_no_wrap(self):
        ps = AnglePose(1)
        d = ps.distance(np.array([0.0]), np.array([1.0]))
        self.assertAlmostEqual(float(d), 1.0)

    def test_distance_wraparound(self):
        """REGRESSION: distance between 359° and 1° is 2°, not 358°."""
        ps = AnglePose(1)
        eps = 0.01
        d = ps.distance(np.array([TWO_PI - eps]), np.array([eps]))
        self.assertAlmostEqual(float(d), 2 * eps, places=6)

    def test_distance_max(self):
        ps = AnglePose(1)
        d = ps.distance(np.array([0.0]), np.array([np.pi]))
        self.assertAlmostEqual(float(d), np.pi, places=6)

    def test_distance_batched_2d(self):
        ps = AnglePose(2)
        p1 = np.array([[0.0, 0.0], [TWO_PI - 0.1, 0.0]])
        p2 = np.array([[0.0, 0.0], [0.1, 0.0]])
        d = ps.distance(p1, p2)
        np.testing.assert_allclose(d, [0.0, 0.2], atol=1e-6)


class TestSerialization(unittest.TestCase):
    def test_roundtrip_euclidean(self):
        ps = EuclideanPose(3)
        restored = PoseSpace.deserialize(ps.serialize())
        self.assertIsInstance(restored, EuclideanPose)
        self.assertEqual(restored.dim, 3)

    def test_roundtrip_angle(self):
        ps = AnglePose(2)
        restored = PoseSpace.deserialize(ps.serialize())
        self.assertIsInstance(restored, AnglePose)
        self.assertEqual(restored.dim, 2)

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            PoseSpace.deserialize({"kind": "bogus", "dim": 2})


if __name__ == "__main__":
    unittest.main()
