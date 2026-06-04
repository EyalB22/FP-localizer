"""Generate the visual aids for the FP_localizer architecture presentation.

Run once:
    python presentation/make_figures.py

PNGs land in `presentation/figures/`.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Arc


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)


ANCHOR_C = "#1a73e8"
POS_C    = "#34a853"
NEG_C    = "#ea4335"
BOX_FC   = "#e8f0fe"
BOX_EC   = "#1a73e8"


def _box(ax, x, y, w, h, label, fc=BOX_FC, ec=BOX_EC, fontsize=10):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.02",
                         fc=fc, ec=ec, lw=1.5)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label,
            ha="center", va="center", fontsize=fontsize)


def _arrow(ax, x1, y1, x2, y2, color="#444"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>", mutation_scale=15,
                          color=color, lw=1.2)
    ax.add_patch(arr)


# ---------------------------------------------------------------- Fig 1 ------
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(13, 2.6))
    items = [
        (0.2,  "Sensor reading\n$v \\in \\mathbb{R}^{d_{in}}$"),
        (2.7,  "Encoder $f_\\theta$\n(MLP)"),
        (5.2,  "Embedding\n$e \\in \\mathbb{R}^{d_{emb}}$\n$\\|e\\| = 1$"),
        (7.7,  "k-NN lookup\nin map DB"),
        (10.2, "Estimated pose\n$(\\alpha, \\beta)$"),
    ]
    for x, label in items:
        _box(ax, x, 0.4, 2.2, 1.6, label, fontsize=10)
    for i in range(len(items) - 1):
        x1 = items[i][0] + 2.2
        x2 = items[i + 1][0]
        _arrow(ax, x1, 1.2, x2, 1.2)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    ax.set_title("Inference pipeline: sensor reading → pose estimate", fontsize=12)
    fig.savefig(os.path.join(OUT, "fig1_pipeline.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2 ------
def fig2_encoder():
    fig, ax = plt.subplots(figsize=(5, 7))
    layers = [
        "Input  ·  $d_{in} = 32$",
        "Dense 128  ·  GELU",
        "Dense 128  ·  GELU",
        "Dense 64   ·  GELU",
        "Dense 32",
        "L2 normalize  ·  $\\|e\\| = 1$",
        "Output  ·  $e \\in \\mathbb{R}^{32}$",
    ]
    n = len(layers)
    for i, label in enumerate(layers):
        y = (n - 1 - i) * 1.0
        _box(ax, 0.5, y, 4, 0.6, label, fontsize=10)
        if i < n - 1:
            _arrow(ax, 2.5, y, 2.5, y - 0.4)
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.5, n + 0.5)
    ax.axis("off")
    ax.set_title("Encoder $f_\\theta$  (shared across all branches)", fontsize=12)
    fig.savefig(os.path.join(OUT, "fig2_encoder.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3 ------
def fig3_siamese():
    fig, ax = plt.subplots(figsize=(11, 5.5))

    branches = [
        ("Anchor $v_a$\n(map cell $i$)", ANCHOR_C),
        ("Positive $v_p$\n(cell $i$ + noise,\nor neighbor + noise)", POS_C),
        ("Negative $v_n$\n(random cell + noise)", NEG_C),
    ]
    for i, (label, color) in enumerate(branches):
        y = 4 - 1.6 * i
        _box(ax, 0.3, y, 2.4, 1.3, label, fc="#fafafa", ec=color, fontsize=9)
        _arrow(ax, 2.7, y + 0.65, 4.0, y + 0.65)
        _box(ax, 4.0, y, 2.0, 1.3, "Encoder\n$f_\\theta$", fontsize=10)
        _arrow(ax, 6.0, y + 0.65, 7.3, y + 0.65)
        emb = ["$e_a$", "$e_p$", "$e_n$"][i]
        _box(ax, 7.3, y, 1.3, 1.3, emb, fc="#fafafa", ec=color, fontsize=14)

    # Dashed line through encoders => shared weights
    top_y = 4 + 0.65
    bot_y = 4 - 1.6 * 2 + 0.65
    ax.plot([5.0, 5.0], [top_y, bot_y], linestyle="--", color="#888", lw=1)
    ax.text(5.2, (top_y + bot_y) / 2, "shared $\\theta$",
            fontsize=10, color="#666", style="italic")

    # Triplet loss
    _box(ax, 9.0, 1.7, 2.4, 1.6,
         "Triplet loss\n$\\mathcal{L}(e_a, e_p, e_n)$",
         fc="#fff3e0", ec="#f57c00", fontsize=10)
    for i in range(3):
        y = 4 - 1.6 * i
        _arrow(ax, 8.6, y + 0.65, 9.0, 2.5)

    ax.set_xlim(0, 11.6)
    ax.set_ylim(0.3, 6)
    ax.axis("off")
    ax.set_title("Siamese training: one encoder, three branches, one loss", fontsize=12)
    fig.savefig(os.path.join(OUT, "fig3_siamese.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4 ------
def fig4_triplet_loss():
    fig, ax = plt.subplots(figsize=(7, 6.5))

    a = np.array([0.0, 0.0])
    p = np.array([0.4, 0.2])
    n = np.array([1.8, 1.3])
    d_ap = np.linalg.norm(a - p)
    margin = 0.6
    safe_r = d_ap + margin

    # Safe-zone disc: negatives must be OUTSIDE
    ax.add_patch(Circle(a, safe_r, fill=True, fc="#fee",
                        ec="#ea4335", lw=1, ls="--", alpha=0.4))
    ax.text(0.0, -safe_r - 0.15,
            "negatives must lie\nbeyond this margin",
            fontsize=10, color="#b71c1c", ha="center")

    # Points
    ax.scatter(*a, s=400, c=ANCHOR_C, zorder=3, edgecolors="k")
    ax.scatter(*p, s=400, c=POS_C,    zorder=3, edgecolors="k")
    ax.scatter(*n, s=400, c=NEG_C,    zorder=3, edgecolors="k")

    ax.text(a[0] - 0.08, a[1] - 0.22, "$e_a$ anchor",
            fontsize=12, ha="right")
    ax.text(p[0] + 0.08, p[1] - 0.22, "$e_p$ positive",
            fontsize=12, ha="left", color="#1b5e20")
    ax.text(n[0] + 0.08, n[1] - 0.22, "$e_n$ negative",
            fontsize=12, ha="left", color="#b71c1c")

    # Distance lines
    ax.plot([a[0], p[0]], [a[1], p[1]], color=POS_C, lw=2.5)
    ax.plot([a[0], n[0]], [a[1], n[1]], color=NEG_C, lw=2.5, ls="--")
    ax.text((a[0] + p[0]) / 2 - 0.2, (a[1] + p[1]) / 2 + 0.05,
            "$d_{ap}$", fontsize=13, color="#1b5e20")
    ax.text((a[0] + n[0]) / 2 + 0.05, (a[1] + n[1]) / 2 - 0.18,
            "$d_{an}$", fontsize=13, color="#b71c1c")

    ax.set_title("Triplet margin loss:\n"
                 "$\\mathcal{L} = \\max(d_{ap}^2 - d_{an}^2 + \\mathrm{margin},\\ 0)$",
                 fontsize=12)
    ax.set_xlim(-1.6, 3)
    ax.set_ylim(-2.0, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(os.path.join(OUT, "fig4_triplet_loss.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5 ------
def fig5_pose_space():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))

    # Left: Euclidean
    ax = axes[0]
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title("EuclideanPose(2)\ndomain $[0, 1]^2$", fontsize=12)
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="#e8f5e9", ec="#2e7d32"))
    p1 = np.array([0.2, 0.3])
    p2 = np.array([0.8, 0.7])
    ax.scatter(*p1, s=160, c="#1a73e8", zorder=3, edgecolors="k")
    ax.scatter(*p2, s=160, c="#ea4335", zorder=3, edgecolors="k")
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "k--")
    midx = (p1[0] + p2[0]) / 2
    midy = (p1[1] + p2[1]) / 2
    ax.text(midx + 0.04, midy, "$d = \\|p_1 - p_2\\|$", fontsize=12)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")

    # Right: Angular (single circle, one axis shown)
    ax = axes[1]
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.8, 1.7)
    ax.set_aspect("equal")
    ax.set_title("AnglePose  ·  one axis shown\ndomain $[0, 2\\pi)$", fontsize=12)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec="#2e7d32", lw=2))

    a1 = np.deg2rad(355)
    a2 = np.deg2rad(5)
    ax.scatter(np.cos(a1), np.sin(a1), s=160, c="#1a73e8",
               zorder=3, edgecolors="k")
    ax.scatter(np.cos(a2), np.sin(a2), s=160, c="#ea4335",
               zorder=3, edgecolors="k")

    arc = Arc((0, 0), 2.0, 2.0, angle=0,
              theta1=-5, theta2=5, color="#2e7d32", lw=4)
    ax.add_patch(arc)
    ax.text(1.2, 0, "short arc\n= true distance",
            fontsize=10, color="#2e7d32", va="center")

    ax.text(0, -1.4,
            "naive mean of 355° and 5°  →  180°  ✗",
            ha="center", fontsize=10, color="#b71c1c")
    ax.text(0, -1.65,
            "circular mean  =  atan2(Σ sin, Σ cos)  →  0°  ✓",
            ha="center", fontsize=10, color="#1b5e20")
    ax.axis("off")

    fig.suptitle("PoseSpace abstraction  —  the master switch",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_pose_space.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 6 ------
def fig6_neighbor_positive():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    G = 6
    xs, ys = np.meshgrid(np.arange(G), np.arange(G))
    xs = xs.flatten()
    ys = ys.flatten()
    anchor_idx = 14
    ax_x, ax_y = xs[anchor_idx], ys[anchor_idx]

    # Left: plain triplet — positive = anchor + noise
    ax = axes[0]
    ax.scatter(xs, ys, s=120, c="#bbb", edgecolors="k")
    ax.scatter(ax_x, ax_y, s=280, c=ANCHOR_C, edgecolors="k",
               zorder=3, label="anchor cell")
    rng = np.random.default_rng(0)
    cloud = rng.normal(0, 0.18, size=(50, 2)) + np.array([ax_x, ax_y])
    ax.scatter(cloud[:, 0], cloud[:, 1], s=20, c=POS_C,
               alpha=0.7, label="positive samples")
    ax.set_title("Plain triplet generator\npositive = anchor + noise", fontsize=12)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    # Right: neighbor-positive (highlight 8 spatial neighbors)
    ax = axes[1]
    ax.scatter(xs, ys, s=120, c="#bbb", edgecolors="k")
    neighbor_pts = [(ax_x + dx, ax_y + dy)
                    for dx in [-1, 0, 1] for dy in [-1, 0, 1]
                    if (dx, dy) != (0, 0)]
    ax.scatter([p[0] for p in neighbor_pts],
               [p[1] for p in neighbor_pts],
               s=200, c="#fdd835", edgecolors="k", zorder=2,
               label="neighbor cells")
    ax.scatter(ax_x, ax_y, s=280, c=ANCHOR_C, edgecolors="k",
               zorder=3, label="anchor cell")

    rng = np.random.default_rng(1)
    # 50% of samples around anchor, 50% spread across neighbors
    n_anchor_samples = 25
    cloud = rng.normal(0, 0.15, size=(n_anchor_samples, 2)) + np.array([ax_x, ax_y])
    ax.scatter(cloud[:, 0], cloud[:, 1], s=20, c=POS_C, alpha=0.7,
               label="positive samples")
    per_nbr = max(1, 25 // len(neighbor_pts))
    for nx, ny in neighbor_pts:
        cloud = rng.normal(0, 0.15, size=(per_nbr, 2)) + np.array([nx, ny])
        ax.scatter(cloud[:, 0], cloud[:, 1], s=20, c=POS_C, alpha=0.7)

    ax.set_title("Neighbor-positive generator\n"
                 "positive = anchor (prob $1-p$) or neighbor (prob $p$) + noise",
                 fontsize=12)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle("Neighbor-positive sampling — teaches embedding smoothness",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_neighbor_positive.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 7 ------
def fig7_topology():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    rng = np.random.default_rng(7)
    N = 700
    theta = rng.uniform(0, 2 * np.pi, N)

    # Left: scrambled — positions random, colors random in 2D
    ax = axes[0]
    pts = rng.normal(0, 1, size=(N, 2))
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=theta, cmap="hsv", s=22)
    ax.set_title("Without neighbor-positives\n"
                 "(clusters separated, but topology scrambled)",
                 fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, label="pose angle")

    # Right: smooth — points on a ring + jitter, color = theta
    ax = axes[1]
    radii = 1.0 + 0.15 * rng.normal(size=N)
    pts = np.stack([radii * np.cos(theta), radii * np.sin(theta)], axis=1)
    pts += rng.normal(0, 0.06, pts.shape)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=theta, cmap="hsv", s=22)
    ax.set_title("With neighbor-positives\n"
                 "(embedding preserves pose topology)",
                 fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, label="pose angle")

    fig.suptitle("Effect of neighbor-positive sampling on embedding structure",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_topology.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_pipeline()
    fig2_encoder()
    fig3_siamese()
    fig4_triplet_loss()
    fig5_pose_space()
    fig6_neighbor_positive()
    fig7_topology()
    print(f"Figures written to: {OUT}")


if __name__ == "__main__":
    main()
