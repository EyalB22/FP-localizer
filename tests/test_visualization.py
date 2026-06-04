"""Tests for visualization helpers.

These verify that the plotting functions don't crash on representative inputs
and produce matplotlib Figure objects. We don't assert on pixel content.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import unittest
import numpy as np

import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt

from fp_localizer.pose_space import AnglePose, EuclideanPose
from fp_localizer.data import make_synthetic_map
from fp_localizer.localizer import Localizer
from fp_localizer.validation import build_held_out_set
from fp_localizer import visualization as viz


def _make_fitted_loc(pose_space, d_in=8):
    vecs, poses = make_synthetic_map(pose_space, grid_size=10, d_in=d_in, seed=0)
    loc = Localizer(d_in=d_in, d_emb=4, pose_space=pose_space,
                    margin=0.2, noise_std=0.05, lr=1e-3)
    loc.build_database(vecs, poses)
    return loc, vecs, poses


class TestPlotTrainingHistory(unittest.TestCase):
    def test_returns_figure(self):
        history = type('H', (), {
            'history': {
                'loss': [1.0, 0.5, 0.25],
                'top1_acc_n1.0': [0.1, 0.5, 0.8],
                'pose_err_mean_n1.0': [1.0, 0.5, 0.2],
            }
        })()
        fig = viz.plot_training_history(history)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_handles_only_loss(self):
        history = type('H', (), {'history': {'loss': [1.0, 0.5]}})()
        fig = viz.plot_training_history(history)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotErrorDistribution(unittest.TestCase):
    def test_returns_figure(self):
        ps = AnglePose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        held = build_held_out_set(vecs, poses, K=20,
                                  noise_levels=(0.5, 1.0),
                                  base_noise_std=0.05, seed=0)
        fig = viz.plot_error_distribution(loc, held)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotErrorHeatmap2D(unittest.TestCase):
    def test_returns_figure_angle_pose(self):
        ps = AnglePose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        held = build_held_out_set(vecs, poses, K=30,
                                  noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        fig = viz.plot_error_heatmap_2d(loc, held, noise_level=1.0)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_returns_figure_euclidean_pose(self):
        ps = EuclideanPose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        held = build_held_out_set(vecs, poses, K=30,
                                  noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        fig = viz.plot_error_heatmap_2d(loc, held, noise_level=1.0)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_rejects_non_2d_pose(self):
        ps = AnglePose(3)
        loc, vecs, poses = _make_fitted_loc(ps)
        held = build_held_out_set(vecs, poses, K=10,
                                  noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        with self.assertRaises(ValueError):
            viz.plot_error_heatmap_2d(loc, held, noise_level=1.0)


class TestPlotEmbeddingProjection(unittest.TestCase):
    def test_returns_figure(self):
        ps = EuclideanPose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        fig = viz.plot_embedding_projection(loc.encoder, vecs, poses)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


class TestAxKwargReuse(unittest.TestCase):
    """Each single-axes plot must draw into a caller-supplied axes."""

    def test_error_distribution_into_ax(self):
        ps = EuclideanPose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        held = build_held_out_set(vecs, poses, K=20,
                                  noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        outer_fig, outer_ax = plt.subplots()
        fig = viz.plot_error_distribution(loc, held, ax=outer_ax)
        self.assertIs(fig, outer_fig)
        plt.close(outer_fig)

    def test_heatmap_into_ax(self):
        ps = EuclideanPose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        held = build_held_out_set(vecs, poses, K=20,
                                  noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        outer_fig, outer_ax = plt.subplots()
        fig = viz.plot_error_heatmap_2d(loc, held, noise_level=1.0, ax=outer_ax)
        self.assertIs(fig, outer_fig)
        plt.close(outer_fig)

    def test_embedding_into_ax(self):
        ps = EuclideanPose(2)
        loc, vecs, poses = _make_fitted_loc(ps)
        outer_fig, outer_ax = plt.subplots()
        fig = viz.plot_embedding_projection(loc.encoder, vecs, poses, ax=outer_ax)
        self.assertIs(fig, outer_fig)
        plt.close(outer_fig)


class TestPlotDashboard(unittest.TestCase):
    def _make_inputs(self, pose_space):
        loc, vecs, poses = _make_fitted_loc(pose_space)
        held = build_held_out_set(vecs, poses, K=30,
                                  noise_levels=(0.5, 1.0),
                                  base_noise_std=0.05, seed=0)
        history = type('H', (), {
            'history': {
                'loss': [1.0, 0.5, 0.25],
                'top1_acc_n0.5': [0.1, 0.4, 0.7],
                'top1_acc_n1.0': [0.05, 0.3, 0.6],
                'pose_err_mean_n0.5': [1.0, 0.4, 0.2],
                'pose_err_mean_n1.0': [1.2, 0.5, 0.3],
            }
        })()
        return history, loc, held, vecs, poses

    def test_returns_single_figure_with_six_axes(self):
        history, loc, held, vecs, poses = self._make_inputs(AnglePose(2))
        fig = viz.plot_dashboard(history, loc, held, vecs, poses,
                                 noise_level=1.0, k=4)
        self.assertIsInstance(fig, plt.Figure)
        # Six panels: 3 training + 3 post-training.
        self.assertEqual(len(fig.axes), 6 + 2)  # 6 panels + 2 colorbars
        plt.close(fig)

    def test_dashboard_handles_euclidean_pose(self):
        history, loc, held, vecs, poses = self._make_inputs(EuclideanPose(2))
        fig = viz.plot_dashboard(history, loc, held, vecs, poses,
                                 noise_level=1.0, k=4)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_dashboard_loss_only_history(self):
        """If validation metrics are missing, dashboard still renders the loss panel."""
        loc, vecs, poses = _make_fitted_loc(AnglePose(2))
        held = build_held_out_set(vecs, poses, K=10, noise_levels=(1.0,),
                                  base_noise_std=0.05, seed=0)
        history = type('H', (), {'history': {'loss': [1.0, 0.5]}})()
        fig = viz.plot_dashboard(history, loc, held, vecs, poses,
                                 noise_level=1.0, k=4)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
