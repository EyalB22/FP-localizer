"""Tests for encoder.build_encoder."""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import unittest
import numpy as np
import tensorflow as tf

from fp_localizer.encoder import build_encoder


class TestBuildEncoder(unittest.TestCase):
    def test_output_shape(self):
        enc = build_encoder(d_in=16, d_emb=8)
        x = np.random.randn(4, 16).astype(np.float32)
        y = enc(x).numpy()
        self.assertEqual(y.shape, (4, 8))

    def test_l2_normalization_on_by_default(self):
        enc = build_encoder(d_in=16, d_emb=8)
        x = np.random.randn(5, 16).astype(np.float32)
        y = enc(x).numpy()
        norms = np.linalg.norm(y, axis=-1)
        np.testing.assert_allclose(norms, np.ones(5), atol=1e-5)

    def test_l2_normalization_can_be_disabled(self):
        enc = build_encoder(d_in=16, d_emb=8, l2_normalize=False)
        x = 5.0 * np.random.randn(5, 16).astype(np.float32)
        y = enc(x).numpy()
        norms = np.linalg.norm(y, axis=-1)
        # With random init + no normalization, norms should not all be ~1.
        self.assertFalse(np.allclose(norms, 1.0, atol=1e-2))

    def test_custom_hidden_layers(self):
        enc = build_encoder(d_in=10, d_emb=4, hidden=(7, 5))
        # Count Dense hidden layers; there should be exactly two before the embedding layer.
        dense_layers = [l for l in enc.layers if isinstance(l, tf.keras.layers.Dense)]
        # Two hidden + one embedding projection
        self.assertEqual(len(dense_layers), 3)
        self.assertEqual(dense_layers[0].units, 7)
        self.assertEqual(dense_layers[1].units, 5)
        self.assertEqual(dense_layers[2].units, 4)

    def test_custom_activation(self):
        # Just verifying the encoder builds and runs with a different activation.
        enc = build_encoder(d_in=16, d_emb=8, activation='relu')
        x = np.random.randn(3, 16).astype(np.float32)
        y = enc(x).numpy()
        self.assertEqual(y.shape, (3, 8))

    def test_d_in_inferable_from_model(self):
        enc = build_encoder(d_in=42, d_emb=8)
        self.assertEqual(enc.input_shape[1], 42)


if __name__ == "__main__":
    unittest.main()
