"""
End-to-end smoke test.

Exercises the full training -> save -> load -> infer pipeline at small scale
for both AnglePose and EuclideanPose, verifying the "swap pose space without
touching anything else" requirement.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tempfile
import unittest
import numpy as np

from fp_localizer.pose_space import AnglePose, EuclideanPose
from fp_localizer.data import make_synthetic_map
from fp_localizer.localizer import Localizer
from fp_localizer.validation import build_held_out_set, ValidationCallback


class TestEndToEndSmoke(unittest.TestCase):
    def _run_pipeline(self, pose_space):
        vecs, poses = make_synthetic_map(pose_space, grid_size=12, d_in=16, seed=0)
        loc = Localizer(d_in=16, d_emb=8, pose_space=pose_space,
                        margin=0.2, noise_std=0.05, lr=1e-3)
        loc.build_database(vecs, poses)
        held = build_held_out_set(vecs, poses, K=50,
                                  noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        cb = ValidationCallback(loc, held,
                                map_vectors=vecs, map_poses=poses, k_eval=4)
        history = loc.fit(vecs, poses, epochs=2, batch_size=32,
                          steps_per_epoch=20, callbacks=[cb], seed=0)

        # History contains loss and the validation metrics.
        self.assertIn('loss', history.history)
        self.assertIn('top1_acc_n1.0', history.history)
        self.assertIn('pose_err_mean_n1.0', history.history)

        # Save -> load roundtrip preserves predictions.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "loc")
            loc.save(ckpt)
            loc2 = Localizer.load(ckpt)
            q = vecs[:3] + 0.01 * np.random.randn(3, 16).astype(np.float32)
            before = loc.localize(q, k=4)
            after = loc2.localize(q, k=4)
            np.testing.assert_allclose(before, after, atol=1e-5)

        return history

    def test_anglepose_pipeline(self):
        self._run_pipeline(AnglePose(2))

    def test_euclideanpose_pipeline(self):
        """REGRESSION: pose-space swap must work with no other code edits."""
        self._run_pipeline(EuclideanPose(2))


if __name__ == "__main__":
    unittest.main()
