---
name: neural-networks-simulation
description: Use when iterating on a neural-network training pipeline — running training experiments, diagnosing failure modes (high loss, plateaued metrics, broken topology), tuning hyperparameters, swapping sampling strategies, or designing the next experiment after looking at a training dashboard. Covers triplet/contrastive learning, embedding-space diagnostics, and the "don't trust low loss" class of bugs.
---

# Neural network experimentation playbook

The hardest part of training a small neural network is **not the architecture** — it's running a tight diagnostic loop that converges on the actual problem instead of stacking changes that confuse cause and effect. This skill is the disciplined version of that loop.

## Before any training run

1. **Frozen multi-noise validation set.** Build it once with a fixed seed, evaluate the same queries every epoch. Without this, metric-vs-epoch curves are uninterpretable — every wiggle could be noise, not learning.
2. **A single dashboard figure** containing loss + every validation metric + at least one embedding-space visualization (PCA, t-SNE, or a 2D projection). One figure means one decision per iteration.
3. **A deployment-realistic noise level on the held-out set, plus 2× and 0.5× of it.** Many failures only surface at one of these. The 0.5× case is the "is the pipeline even alive" check; the 2× case is the catastrophic-miss check.
4. **A spot-check print after training.** One query, predicted output, ground truth, error in the natural metric of the task. Catches order-of-magnitude bugs that aggregate metrics can hide.

## Reading a training dashboard

Walk the panels in this order. Stop at the first one that's off.

1. **Loss curve.** Is it decreasing? Plateaued? Wandering near machine epsilon? *Near-zero wandering means trivial triplets / trivial regression — your data isn't hard enough.* High and flat means the model isn't learning at all (wrong LR, broken gradients, mismatched shapes).
2. **Validation accuracy / pose-error / whatever the headline task metric is.** Is it improving in lockstep with the loss, or decoupled? Decoupled = the loss is measuring something other than the task.
3. **Per-noise-level breakdown.** At low noise: should be near-perfect. At high noise: should still be better than random. A flat catastrophic-miss line at high noise often means the embedding has no topology — neighbors are landing randomly.
4. **Error distribution histogram.** Bimodal (spike at zero + long tail) is normal. Wide flat plateau means "when wrong, wrong randomly" — embedding lacks structure. Concentrated spike near zero at all noise levels = healthy.
5. **Error heatmap over input space.** Uniform = noise-induced failures (fix with more capacity, more training, or better sampling). Localized hotspots = structural ambiguity (fix with hard negatives or better discriminative features).
6. **Embedding visualization (PCA / projection).** Colors random / scrambled = topology not learned, only cluster separation. Smooth gradient = topology learned. This panel often catches problems before any scalar metric does.

## Choosing the next experiment

After the dashboard tells you something is off, **change exactly one thing**. The instinct to bundle three improvements together is what makes ML debugging take weeks.

Priority order when picking what to change:

1. **Trivial causes first.** Noise too low? Epochs too few? Validation set too small? LR way off? These are five-minute checks and they account for most "the model is broken" reports.
2. **Architecture last.** Bigger model / deeper / different activation is the slowest, most expensive change to verify, and it almost never fixes a diagnostic issue that wasn't actually a capacity issue.
3. **Sampling strategy mid.** Hard-negative mining, neighbor-positives, curriculum schedules — these change *what the loss is rewarding* and often fix structural problems (no embedding smoothness, persistent ambiguity) more cheaply than architectural changes.
4. **Lookup / inference math.** If the embedding is fine but the downstream metric is bad, the bug is in the lookup (wrong distance metric, wrong blending, wrong wraparound handling). Don't retrain; fix the math.

## Specific failure-mode → fix table

| Symptom | Most likely cause | First thing to try |
|---|---|---|
| Loss → 0 fast, validation metric still bad | Triplets trivially satisfied; data too easy | **Raise the noise level** during training |
| Loss plateaus high | LR wrong / gradients dead / shape mismatch | Drop LR 10×; check `model.summary()` shapes |
| Top-1 accuracy great, pose/regression error still bad | Embedding clusters separated but no topology | **Add neighbor-positive sampling** |
| Low-noise great, high-noise catastrophic | Embedding has no smoothness | Same as above |
| Localized error hotspots in heatmap | Two regions of input space are ambiguous | Add hard-negative mining biased toward those regions |
| PCA looks scrambled (random colors) | Encoder memorized cells, didn't learn topology | Neighbor-positives, curriculum, or contrastive loss with explicit similarity |
| Validation metric wiggles wildly epoch-to-epoch | Held-out set re-sampled each epoch | **Freeze the validation set with a fixed seed** |
| Numbers great but spot-check is wildly wrong | Aggregate metric averages over a wrap-around / log-scale / categorical bug | Implement the metric in the task's natural domain |

## Disciplined diffs between runs

When comparing two training runs, build a table — by hand or programmatically — with **the same metrics at the same epoch** and only the changed config above it. Don't compare "the latest run vs my memory of how it used to look." That's how 4pp moves get reported as 0pp and 0.5pp moves get reported as breakthroughs.

Typical comparison table format:

```
                       baseline   new
loss plateau           0.0010    0.0008
top1_acc_n=1.0         0.68      0.72
top1_acc_n=2.0         0.20      0.22
pose_err_mean_n=2.0    0.65      0.62
PCA panel              clean     messy
```

The last row matters — qualitative observations of the visualization belong in the diff, not just scalars.

## Saving models with custom layers

If the network contains `Lambda` layers or other non-serializable pieces (L2-normalize is the classic example), **save weights only**:

```python
encoder.save_weights(path + "_encoder.weights.h5")
# plus a JSON config to rebuild the architecture
```

Don't use `model.save(path + ".keras")` — Keras will refuse to deserialize the Lambda for safety reasons. Trying to work around it with `safe_mode=False` reopens the security hole the check exists to plug.

## When to stop iterating

Three checks. Stop when **all three** are healthy:

1. Validation metrics plateau at a good level (top-1 high, task-error low at deployment noise).
2. The error distribution at deployment noise has the bulk of mass concentrated near zero, not spread out.
3. The embedding visualization shows the topology you'd expect — smooth gradient if pose is continuous, clean separated clusters if pose is categorical.

If only the metrics are good but the embedding looks broken, you're one noise-level upgrade away from a regression. Don't ship yet.

If only the embedding looks great but the metrics are mediocre, the lookup / inference math is the bug, not the network. Don't retrain — fix the lookup.

## When to involve the user

This skill is autonomous on **diagnosis** (reading the dashboard, proposing the next experiment). It is **not** autonomous on:

- Running long training jobs that consume hours
- Changing the architecture or loss function (these need explicit user buy-in)
- Deciding when "good enough" is good enough — the user owns the deployment threshold

Always show the user the dashboard and the proposed next-experiment delta as a single message before kicking off a run that takes more than a couple of minutes.
