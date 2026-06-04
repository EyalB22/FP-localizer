# Fingerprint Localization

Sensor-fingerprint to pose localization via a Siamese encoder trained with triplet margin loss. A *map* of cells, each with a known pose and a known sensor reading, is encoded into a unit-sphere embedding space; at inference time a noisy reading is encoded, the nearest map cells are looked up in embedding space, and their poses are blended back to a final pose estimate.

The pose type — Euclidean coordinates or wrap-around angles — is a one-line master switch (`POSE_SPACE`) that the rest of the pipeline reads from. The same code trains and infers on a `[0, 1]²` Cartesian map or a `[0, 2π)²` angular map without further edits.

## Quick start

```powershell
# 1. Anaconda environment (tensorflow + numpy + matplotlib + pytest)
conda create -n fp python=3.11
conda activate fp
pip install tensorflow numpy matplotlib pytest

# 2. Run the tests
pytest

# 3. Run an end-to-end training cycle on the synthetic example
python train.py

# 4. Inference on a saved checkpoint
python predict.py
```

`train.py` is structured with `# %%` cell markers so you can run it section by section in VSCode's Python interactive window — change one knob in the CONFIG block at the top and re-run only the affected cells.

## What you get out of `train.py`

- A trained encoder + embedding database saved under `checkpoint/`
- A six-panel dashboard figure: training loss, top-1 accuracy and pose-error curves at three noise levels, per-query error histogram, error heatmap across the 2D pose space, and a PCA projection of the encoder embedding colored by pose
- A spot-check print: one noisy query, its true pose, predicted pose, and error in the pose-space's natural metric

The dashboard is the primary diagnostic surface — see [presentation/slides.md](presentation/slides.md) for the architectural story.

## Project layout

```
Fingerprinting localization/
├── fp_localizer/             # the package
│   ├── pose_space.py         # PoseSpace / EuclideanPose / AnglePose (master switch)
│   ├── encoder.py            # build_encoder (MLP + L2-normalize)
│   ├── triplet.py            # triplet model + loss + TripletGenerator + NeighborPositiveGenerator
│   ├── data.py               # make_synthetic_map / load_map / save_map
│   ├── localizer.py          # Localizer (encoder + database + lookup, save/load)
│   ├── validation.py         # build_held_out_set + ValidationCallback
│   └── visualization.py      # plot_dashboard + per-panel plotters
├── tests/                    # pytest suite, ~86 tests
├── train.py                  # cell-by-cell training driver (CONFIG block on top)
├── predict.py                # cell-by-cell inference driver
├── presentation/             # architecture slides + figures
├── reference/                # original single-file prototype, kept for reference
└── checkpoint/               # weights + database + config (after first train)
```

## Switching the pose type

Open [train.py](train.py) and edit one line:

```python
POSE_SPACE = AnglePose(2)      # wrap-around 2-angle map (default)
# POSE_SPACE = EuclideanPose(2)  # plain 2D Cartesian map
```

The synthetic data range, the k-NN blending math, the validation distance metric, and the dashboard's axis labels all adapt automatically.

## Using real fingerprint data

Drop your fingerprints into two `.npy` files and switch `DATA_SOURCE` in [train.py](train.py):

```python
DATA_SOURCE  = "file"
VECTORS_PATH = "path/to/your_vectors.npy"   # shape (N, d_in)
POSES_PATH   = "path/to/your_poses.npy"     # shape (N, P)
```

The pose dimension `P` and the input dimension `d_in` are inferred from the arrays — no other edits.

## Extending the sampling strategy

The triplet generator exposes three hooks:

- `sample_anchors(batch_size) → indices`
- `make_positives(anchor_idx, anchor_vecs) → positives`
- `make_negatives(anchor_idx, anchor_vecs) → negatives`

Subclass `TripletGenerator` and override any of these to add hard-negative mining, neighbor-positive sampling (already shipped as `NeighborPositiveGenerator`), curriculum noise schedules, etc., without touching the rest of the pipeline.

## Testing

```powershell
pytest                            # full suite
pytest tests/test_pose_space.py   # one module
pytest -k neighbor                # one topic
```

Tests use synthetic toy maps and a fixed seed so they're deterministic and run in seconds.
