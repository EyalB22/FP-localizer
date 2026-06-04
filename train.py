"""
Training driver. Run in VSCode's Python interactive window cell-by-cell, or
end-to-end with `python train.py`.

Every knob the user is expected to touch lives in the CONFIG block right
below. The master switch is POSE_SPACE -- swap it between AnglePose(2) and
EuclideanPose(2) and the rest of the pipeline (synthetic data range, k>1
blending, validation distance metric, plots) adapts automatically.
"""

# %% Imports + CONFIG
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib.pyplot as plt

from fp_localizer.pose_space import AnglePose, EuclideanPose
from fp_localizer.data import make_synthetic_map, load_map
from fp_localizer.localizer import Localizer
from fp_localizer.validation import build_held_out_set, ValidationCallback
from fp_localizer import visualization as viz


# ------- MASTER SWITCH -----------------------------------------------------
POSE_SPACE = AnglePose(2)        # try EuclideanPose(2) to see the swap in action
# ---------------------------------------------------------------------------

# Data
DATA_SOURCE     = "synthetic"    # "synthetic" or "file"
GRID_SIZE       = 60             # only used when DATA_SOURCE == "synthetic"
VECTORS_PATH    = "map_vectors.npy"
POSES_PATH      = "map_poses.npy"
D_IN            = 32             # synthetic fingerprint dim; ignored for "file"

# Encoder
D_EMB           = 32
HIDDEN          = (128, 128, 64)
ACTIVATION      = "gelu"

# Training
MARGIN          = 0.2
NOISE_STD       = 0.30   # raised from 0.05 so training has a real signal
LR              = 1e-3
EPOCHS          = 40
BATCH_SIZE      = 64
STEPS_PER_EPOCH = 200
TRAIN_SEED      = 0

# Neighbor-positive sampling (algorithmic upgrade #3a)
# Set USE_NEIGHBOR_POSITIVES=True to encourage embedding-space smoothness
# (cells that are pose-neighbors should also be embedding-neighbors).
USE_NEIGHBOR_POSITIVES = True
N_NEIGHBORS            = 8
P_NEIGHBOR             = 0.5

# Validation
K_VAL           = 1000
NOISE_LEVELS    = (0.5, 1.0, 2.0)
VAL_SEED        = 0
K_EVAL          = 1   # k=1 sidesteps the blending-of-random-neighbors issue

# Inference (used by both training-time validation and predict.py defaults)
K_BLEND         = 1   # match K_EVAL so dashboard shows the same metric
TAU             = 1.0

# Output
CHECKPOINT_PATH = "checkpoint/loc"


# %% Build / load the map
if DATA_SOURCE == "synthetic":
    map_vectors, map_poses = make_synthetic_map(
        POSE_SPACE, grid_size=GRID_SIZE, d_in=D_IN, seed=0)
elif DATA_SOURCE == "file":
    map_vectors, map_poses = load_map(VECTORS_PATH, POSES_PATH)
else:
    raise ValueError(f"DATA_SOURCE must be 'synthetic' or 'file', got {DATA_SOURCE!r}")
d_in = map_vectors.shape[1]
print(f"Map: {map_vectors.shape[0]} cells, d_in={d_in}, "
      f"pose_dim={map_poses.shape[1]}, pose_space={type(POSE_SPACE).__name__}")


# %% Build localizer
loc = Localizer(
    d_in=d_in,
    d_emb=D_EMB,
    pose_space=POSE_SPACE,
    margin=MARGIN,
    noise_std=NOISE_STD,
    lr=LR,
    hidden=HIDDEN,
    activation=ACTIVATION,
    k_blend_temperature=TAU,
)
loc.build_database(map_vectors, map_poses)
print("Encoder + initial database built.")


# %% Build held-out validation set (frozen across epochs)
held = build_held_out_set(
    map_vectors, map_poses,
    K=K_VAL, noise_levels=NOISE_LEVELS,
    base_noise_std=NOISE_STD, seed=VAL_SEED)
print(f"Held-out set: K={K_VAL} per noise level {NOISE_LEVELS}.")


# %% Train
val_cb = ValidationCallback(
    loc, held,
    map_vectors=map_vectors, map_poses=map_poses,
    k_eval=K_EVAL)
history = loc.fit(
    map_vectors, map_poses,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    steps_per_epoch=STEPS_PER_EPOCH,
    callbacks=[val_cb],
    seed=TRAIN_SEED,
    use_neighbor_positives=USE_NEIGHBOR_POSITIVES,
    n_neighbors=N_NEIGHBORS,
    p_neighbor=P_NEIGHBOR,
)


# %% Refresh embedding database after training
loc.build_database(map_vectors, map_poses)
print("Database refreshed with trained encoder.")


# %% Plot dashboard (all six panels in one figure)
fig_dash = viz.plot_dashboard(
    history, loc, held, map_vectors, map_poses,
    noise_level=1.0, k=K_BLEND)
plt.show()


# %% (optional) full training history with every metric
# Useful if the dashboard's three training-time panels aren't enough.
# fig_hist = viz.plot_training_history(history); plt.show()


# %% Spot-check a single noisy query
rng = np.random.default_rng(123)
i = int(rng.integers(0, len(map_vectors)))
noisy = map_vectors[i] + (NOISE_STD * rng.standard_normal(d_in).astype(np.float32))
pred = loc.localize(noisy, k=K_BLEND)
true = map_poses[i]
err = POSE_SPACE.distance(pred, true)
print(f"True pose:  {true}")
print(f"Pred pose:  {pred}")
print(f"Error:      {float(err):.4f}")


# %% Save checkpoint
os.makedirs(os.path.dirname(CHECKPOINT_PATH) or ".", exist_ok=True)
loc.save(CHECKPOINT_PATH)
print(f"Checkpoint saved to: {CHECKPOINT_PATH}_*")
