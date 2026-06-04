"""
Matplotlib plotting helpers for inspecting a trained Localizer.

Every single-axes function accepts an optional ``ax`` keyword. When ``ax`` is
omitted the function creates its own figure and returns it; when ``ax`` is
passed the function draws into the given axes and returns the parent figure.
This is what lets ``plot_dashboard`` lay every plot out in one figure.
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------

def plot_training_history(history, fig=None):
    """One subplot per metric in history.history.

    Loss is always shown first. Validation metrics with the same stem but
    different noise levels (e.g. top1_acc_n0.5, top1_acc_n1.0) are grouped
    into a single subplot with lines per noise level.
    """
    hist = history.history if hasattr(history, "history") else history

    # Group keys by stem ("top1_acc_n1.0" -> stem "top1_acc").
    groups = {}
    for k in hist.keys():
        if "_n" in k and k != "loss":
            stem, _ = k.rsplit("_n", 1)
        else:
            stem = k
        groups.setdefault(stem, []).append(k)

    stems = sorted(groups.keys(), key=lambda s: (s != "loss", s))
    n = len(stems)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    if fig is None:
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows),
                                 squeeze=False)
    else:
        axes = fig.subplots(rows, cols, squeeze=False)

    for ax, stem in zip(axes.ravel(), stems):
        _plot_history_panel(ax, hist, stem, groups[stem])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def _plot_history_panel(ax, hist, stem, keys):
    """Draw one history-metric subplot into a given axes."""
    for k in sorted(keys):
        if "_n" in k:
            label = k.split("_n")[-1]
            ax.plot(hist[k], label=f"noise={label}")
        else:
            ax.plot(hist[k])
    ax.set_title(stem)
    ax.set_xlabel("epoch")
    if any("_n" in k for k in keys):
        ax.legend(fontsize=8)


# ---------------------------------------------------------------------------

def plot_error_distribution(localizer, held_out_set, bins=30, k=4, ax=None):
    """Histogram of per-query pose errors, one curve per noise level."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure
    ps = localizer.pose_space
    for nl, (queries, true_poses, _) in sorted(held_out_set.items()):
        preds = localizer.localize(queries, k=k)
        errs = ps.distance(preds, true_poses)
        ax.hist(errs, bins=bins, alpha=0.45, label=f"noise={nl}")
    ax.set_xlabel(f"pose error ({type(ps).__name__})")
    ax.set_ylabel("count")
    ax.set_title("Per-query pose error distribution")
    ax.legend()
    return fig


# ---------------------------------------------------------------------------

def plot_error_heatmap_2d(localizer, held_out_set, noise_level, k=4, ax=None):
    """Scatter held-out true poses, colored by error magnitude.

    Only valid for 2D pose spaces. Axis labels and ranges come from the
    pose space's metadata.
    """
    ps = localizer.pose_space
    if ps.dim != 2:
        raise ValueError(
            f"plot_error_heatmap_2d requires pose_space.dim == 2, got {ps.dim}")
    if noise_level not in held_out_set:
        raise ValueError(
            f"noise_level {noise_level} not in held_out_set "
            f"(have {list(held_out_set.keys())})")

    queries, true_poses, _ = held_out_set[noise_level]
    preds = localizer.localize(queries, k=k)
    errs = ps.distance(preds, true_poses)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    sc = ax.scatter(true_poses[:, 0], true_poses[:, 1],
                    c=errs, s=14, cmap='viridis')
    labels = ps.axis_labels
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ranges = ps.axis_ranges
    ax.set_xlim(*ranges[0])
    ax.set_ylim(*ranges[1])
    ax.set_title(f"Pose error over the 2D pose space  (noise={noise_level})")
    fig.colorbar(sc, ax=ax, label="error")
    return fig


# ---------------------------------------------------------------------------

def plot_embedding_projection(encoder, map_vectors, map_poses,
                              color_axis=0, n_components=2, ax=None):
    """PCA the encoder's outputs to 2D and scatter, colored by one pose axis.

    Sanity check: nearby poses should end up nearby in embedding space.
    """
    emb = encoder.predict(np.asarray(map_vectors, dtype=np.float32),
                          batch_size=512, verbose=0)
    X = emb - emb.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    proj = X @ Vt[:n_components].T

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure
    sc = ax.scatter(proj[:, 0], proj[:, 1],
                    c=map_poses[:, color_axis], s=8, cmap='hsv')
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Encoder embedding (PCA), colored by pose axis {color_axis}")
    fig.colorbar(sc, ax=ax, label=f"pose[{color_axis}]")
    return fig


# ---------------------------------------------------------------------------

def plot_dashboard(history, localizer, held_out_set,
                   map_vectors, map_poses,
                   noise_level=1.0, k=4, color_axis=0,
                   figsize=(16, 9)):
    """One figure with every diagnostic plot side by side.

    Layout (2 rows x 3 cols):
        loss  |  top-1 accuracy  |  mean pose error          (training-time)
        error histogram  |  error heatmap  |  embedding PCA  (post-training)

    Training-history panels are picked from the most informative metric stems
    (loss, top1_acc, pose_err_mean). Other metrics (top4_acc, pose_err_median)
    are still available via ``plot_training_history`` if you want the full set.
    """
    hist = history.history if hasattr(history, "history") else history

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.30)

    # Row 1: training-time signals -----------------------------------------
    ax_loss = fig.add_subplot(gs[0, 0])
    _plot_history_panel(ax_loss, hist, stem="loss",
                        keys=[k for k in hist if k == "loss"])

    ax_top1 = fig.add_subplot(gs[0, 1])
    top1_keys = [k for k in hist if k.startswith("top1_acc_n")]
    if top1_keys:
        _plot_history_panel(ax_top1, hist, stem="top1_acc", keys=top1_keys)
        ax_top1.set_ylim(0, 1.02)
    else:
        ax_top1.set_title("top1_acc (no validation metrics)")
        ax_top1.axis("off")

    ax_perr = fig.add_subplot(gs[0, 2])
    perr_keys = [k for k in hist if k.startswith("pose_err_mean_n")]
    if perr_keys:
        _plot_history_panel(ax_perr, hist, stem="pose_err_mean", keys=perr_keys)
    else:
        ax_perr.set_title("pose_err_mean (no validation metrics)")
        ax_perr.axis("off")

    # Row 2: post-training diagnostics -------------------------------------
    ax_hist = fig.add_subplot(gs[1, 0])
    plot_error_distribution(localizer, held_out_set, k=k, ax=ax_hist)

    ax_heat = fig.add_subplot(gs[1, 1])
    plot_error_heatmap_2d(localizer, held_out_set,
                          noise_level=noise_level, k=k, ax=ax_heat)

    ax_emb = fig.add_subplot(gs[1, 2])
    plot_embedding_projection(localizer.encoder, map_vectors, map_poses,
                              color_axis=color_axis, ax=ax_emb)

    return fig
