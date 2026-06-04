"""
Inference driver. Mirrors train.py's #%% layout.

Loads a checkpoint produced by train.py, runs the encoder on a batch of query
vectors, and reports predicted poses. The PoseSpace travels with the
checkpoint, so this script does not need to know whether the model was trained
on angles or coordinates.
"""

# %% Imports + CONFIG
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib.pyplot as plt

from fp_localizer.localizer import Localizer


CHECKPOINT_PATH = "checkpoint/loc"

# Where queries come from. Two paths:
#   "file"   -> np.load(QUERIES_PATH)
#   "inline" -> synthesize a small noisy sample for a sanity check
QUERY_SOURCE  = "inline"
QUERIES_PATH  = "queries.npy"

# When QUERY_SOURCE == "inline", we sample from the loaded localizer's DB.
INLINE_N      = 5
INLINE_NOISE  = 0.05
INLINE_SEED   = 7

K_BLEND       = 4
OUTPUT_PATH   = None     # set to e.g. "predictions.npy" to save


# %% Load checkpoint
loc = Localizer.load(CHECKPOINT_PATH)
print(f"Loaded localizer with pose_space={type(loc.pose_space).__name__}, "
      f"d_in={loc.d_in}, d_emb={loc.d_emb}.")
if loc.db_emb is None:
    raise RuntimeError(
        "Checkpoint has no database. Re-run train.py with the save cell "
        "AFTER build_database, or rebuild the database manually here.")


# %% Load / construct queries
if QUERY_SOURCE == "file":
    queries = np.load(QUERIES_PATH).astype(np.float32, copy=False)
    truth = None
elif QUERY_SOURCE == "inline":
    # Sample noisy queries from the localizer's own database (true poses known).
    rng = np.random.default_rng(INLINE_SEED)
    # We need the raw map vectors -- which the checkpoint does not store --
    # so inline mode falls back to using the *embeddings'* nearest cell as a
    # synthetic query. For a more realistic inline test, point QUERY_SOURCE at
    # a file produced by saving (map_vectors + noise) yourself.
    # Here we use db_emb's nearest pre-images: choose random cells and use
    # their stored poses as a "would-be true" reference, with synthetic queries
    # built by adding Gaussian noise to the corresponding raw vectors only if
    # they were saved alongside (not the case in our schema). So instead, we
    # synthesize "queries" by perturbing the embedding-space nearest cells'
    # poses themselves -- not a perfect noise simulation but enough for a
    # smoke test.
    idx = rng.integers(0, loc.db_emb.shape[0], size=INLINE_N)
    # Use the encoder to invert via re-encoding is not possible without raw
    # vectors. For a true inline test, run this script right after train.py
    # (still has map_vectors in scope) or call predict from your own script.
    raise RuntimeError(
        "Inline query construction needs the raw map vectors, which the "
        "checkpoint does not store. Either:\n"
        "  1) save your queries to a .npy file and set QUERY_SOURCE='file', or\n"
        "  2) construct `queries` directly in this cell from data you have."
    )
else:
    raise ValueError(f"unknown QUERY_SOURCE: {QUERY_SOURCE!r}")
print(f"Queries: shape={queries.shape}")


# %% Localize
predictions = loc.localize(queries, k=K_BLEND)
print(f"Predictions: shape={predictions.shape}")
print(f"First few:\n{predictions[:5]}")


# %% Plot predictions over the pose space (only for 2D pose spaces)
if loc.pose_space.dim == 2:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(loc.db_poses[:, 0], loc.db_poses[:, 1],
               s=4, c='lightgray', label='database')
    ax.scatter(predictions[:, 0], predictions[:, 1],
               s=24, c='C1', label='predictions')
    labels = loc.pose_space.axis_labels
    lo0, hi0 = loc.pose_space.axis_ranges[0]
    lo1, hi1 = loc.pose_space.axis_ranges[1]
    ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1])
    ax.set_xlim(lo0, hi0); ax.set_ylim(lo1, hi1)
    ax.legend()
    ax.set_title("Predicted poses on the pose space")
    plt.show()


# %% Save predictions (optional)
if OUTPUT_PATH:
    np.save(OUTPUT_PATH, predictions)
    print(f"Predictions saved to {OUTPUT_PATH}")
