"""Tests for validation.build_held_out_set and ValidationCallback."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import unittest
import numpy as np

from fp_localizer.pose_space import AnglePose, EuclideanPose
from fp_localizer.data import make_synthetic_map
from fp_localizer.localizer import Localizer
from fp_localizer.validation import build_held_out_set, ValidationCallback


class TestBuildHeldOutSet(unittest.TestCase):
    def test_structure_and_shapes(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=8, seed=0)
        K = 50
        noise_levels = (0.5, 1.0, 2.0)
        held = build_held_out_set(vecs, poses, K=K, noise_levels=noise_levels,
                                  base_noise_std=0.05, seed=42)
        self.assertEqual(set(held.keys()), set(noise_levels))
        for nl in noise_levels:
            q, p, idx = held[nl]
            self.assertEqual(q.shape, (K, 8))
            self.assertEqual(p.shape, (K, 2))
            self.assertEqual(idx.shape, (K,))

    def test_determinism_same_seed(self):
        ps = AnglePose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=8, d_in=4, seed=0)
        h1 = build_held_out_set(vecs, poses, K=20, noise_levels=(1.0,),
                                base_noise_std=0.05, seed=0)
        h2 = build_held_out_set(vecs, poses, K=20, noise_levels=(1.0,),
                                base_noise_std=0.05, seed=0)
        np.testing.assert_array_equal(h1[1.0][0], h2[1.0][0])
        np.testing.assert_array_equal(h1[1.0][2], h2[1.0][2])

    def test_different_seeds_differ(self):
        ps = AnglePose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=8, d_in=4, seed=0)
        h1 = build_held_out_set(vecs, poses, K=20, noise_levels=(1.0,),
                                base_noise_std=0.05, seed=0)
        h2 = build_held_out_set(vecs, poses, K=20, noise_levels=(1.0,),
                                base_noise_std=0.05, seed=1)
        self.assertFalse(np.array_equal(h1[1.0][0], h2[1.0][0]))

    def test_query_is_cell_vector_plus_noise(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=8, d_in=4, seed=0)
        base = 0.05
        held = build_held_out_set(vecs, poses, K=100,
                                  noise_levels=(1.0,),
                                  base_noise_std=base, seed=0)
        q, p, idx = held[1.0]
        noise = q - vecs[idx]
        # Std should be close to base * 1.0 = 0.05 across all entries.
        self.assertAlmostEqual(float(noise.std()), base, delta=0.02)

    def test_higher_noise_level_yields_larger_noise(self):
        ps = EuclideanPose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=8, d_in=4, seed=0)
        held = build_held_out_set(vecs, poses, K=200,
                                  noise_levels=(0.5, 2.0),
                                  base_noise_std=0.05, seed=0)
        n_low = held[0.5][0] - vecs[held[0.5][2]]
        n_high = held[2.0][0] - vecs[held[2.0][2]]
        self.assertGreater(n_high.std(), n_low.std() * 2.5)


class TestValidationCallback(unittest.TestCase):
    def _make_loc_and_holdout(self):
        ps = AnglePose(2)
        vecs, poses = make_synthetic_map(ps, grid_size=10, d_in=8, seed=0)
        loc = Localizer(d_in=8, d_emb=4, pose_space=ps,
                        margin=0.2, noise_std=0.05, lr=1e-3)
        loc.build_database(vecs, poses)
        held = build_held_out_set(vecs, poses, K=30, noise_levels=(0.5, 1.0),
                                  base_noise_std=0.05, seed=0)
        return loc, held, vecs, poses

    def test_metrics_written_to_logs(self):
        loc, held, _, _ = self._make_loc_and_holdout()
        cb = ValidationCallback(loc, held, k_eval=4)
        logs = {}
        cb.on_epoch_end(0, logs)
        # Expect at least these keys (per noise level): top1_acc, top4_acc, pose_err_mean, pose_err_median
        for nl in (0.5, 1.0):
            for stem in ("top1_acc", "top4_acc", "pose_err_mean", "pose_err_median"):
                key = f"{stem}_n{nl}"
                self.assertIn(key, logs, f"missing metric {key}")
                self.assertTrue(np.isfinite(logs[key]))

    def test_top1_is_fraction_in_zero_one(self):
        loc, held, _, _ = self._make_loc_and_holdout()
        cb = ValidationCallback(loc, held, k_eval=4)
        logs = {}
        cb.on_epoch_end(0, logs)
        for nl in (0.5, 1.0):
            v = logs[f"top1_acc_n{nl}"]
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_median_le_mean_on_typical_data(self):
        """Sanity: pose error median is rarely much larger than the mean
        (the right-tail is what pulls the mean up). We don't strictly require
        median <= mean but they should be within an order of magnitude."""
        loc, held, _, _ = self._make_loc_and_holdout()
        cb = ValidationCallback(loc, held, k_eval=4)
        logs = {}
        cb.on_epoch_end(0, logs)
        m = logs["pose_err_mean_n1.0"]
        med = logs["pose_err_median_n1.0"]
        self.assertGreater(m, 0.0)
        self.assertGreater(med, 0.0)
        # crude sanity: same order of magnitude
        self.assertLess(med, 10 * m)
        self.assertLess(m, 10 * med)


if __name__ == "__main__":
    unittest.main()
