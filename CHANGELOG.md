# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-06-04

First modular release. Refactors the single-file `FP_localizer.py` prototype into a tested, interactive package.

### Added

- **`fp_localizer` package** — eight modules split by responsibility (pose space, encoder, triplet, data, localizer, validation, visualization, and the public `__init__`).
- **`PoseSpace` abstraction** as the master switch for pose semantics. `EuclideanPose(dim)` for plain Cartesian maps, `AnglePose(n_angles)` for wrap-around maps with circular mean (`atan2(Σ w·sinθ, Σ w·cosθ)`) and circular distance (`min(|Δ|, 2π − |Δ|)`). Pose semantics live in exactly one place; data ranges, blending math, validation metric, and plot axes all read from it.
- **Hook-based triplet generator.** `TripletGenerator` exposes `sample_anchors`, `make_positives`, `make_negatives` so future sampling strategies subclass cleanly.
- **`NeighborPositiveGenerator`** — with probability `p_neighbor`, the positive is drawn from one of the anchor's nearest cells in pose space (computed via the configured `PoseSpace`, so wraparound is handled). Encourages embedding-space smoothness — neighbors in pose should be neighbors in embedding.
- **`Localizer` class** ties encoder + triplet model + database + lookup together. Supports `k > 1` pose blending with temperature `τ` via the pose space's `weighted_mean`. Save/load is weights-only (sidesteps Keras Lambda deserialization) plus a JSON config plus an `.npz` database.
- **`build_held_out_set`** — frozen, multi-noise-level held-out validation set so per-epoch metrics are comparable across epochs.
- **`ValidationCallback`** — Keras callback that rebuilds the database each epoch and writes top-1 / top-k accuracy and mean/median pose error (per noise level) into `logs`. Metrics flow through `history.history` for plotting.
- **`plot_dashboard`** — six-panel figure combining loss, accuracy and pose-error curves at three noise levels, error histogram, error heatmap across the 2D pose space, and PCA of the encoder embedding.
- **`make_synthetic_map`** — pose-space-aware example data so swapping `AnglePose(2) ↔ EuclideanPose(2)` produces a different (but still plausible) toy map with no other edits.
- **`load_map` / `save_map`** — `.npy` round-trip for user-supplied fingerprint data.
- **Driver scripts.** `train.py` and `predict.py` both use `# %%` VSCode cell markers and a single CONFIG block at the top — one knob change, one cell re-run.
- **Tests** — ~86 pytest cases covering pose space math (including wraparound), encoder shapes and L2 norm, triplet loss math and gradient flow, sampling generators (including neighbor-table correctness for both grid and angular wraparound), data loaders, save/load round-trip, validation callback, and visualization smoke tests.
- **Presentation deck** — `presentation/slides.md` + `make_figures.py` produce a 14-slide architecture overview with seven matplotlib-generated diagrams. Renders as plain markdown or as Marp slides.

### Algorithmic decisions

- **L2-normalized embeddings.** Final encoder layer constrains `‖e‖ = 1` so triplet margin loss operates on the unit sphere — distances become angles, scale is fixed.
- **Random negatives.** Sampled uniformly from non-anchor cells. Hard-negative mining is deferred — error-heatmap diagnostics show no persistent ambiguous regions in the synthetic example, so the gain would be small at this stage.
- **Master-switch design.** `POSE_SPACE`, `DATA_SOURCE`, and `USE_NEIGHBOR_POSITIVES` are the three top-level knobs that change behavior end-to-end from one config line.

### Known limitations

- `predict.py` currently expects the checkpoint produced by `train.py`; no streaming inference path.
- `CompositePose` (mixed Euclidean + angular axes, e.g. `(x, y, θ)`) is planned but not implemented.
- Dense numpy k-NN lookup; no FAISS / approximate index. Fine for `N ≲ 10⁵`.
- Hard-negative mining seam exists (override `make_negatives`) but is not implemented.

### Reference

- `reference/FP_localizer.py` — the original single-file prototype — is kept for reference.
