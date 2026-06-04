---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->

# Fingerprint-based Pose Localization
## Architecture & Design

A Siamese encoder, triplet learning, and pose-space-aware lookup.

---

## The problem

We have a **map** of $N$ cells. Each cell has:

- a known **pose** $p_i$  (in our case, two angles $(\alpha_i, \beta_i)$)
- a known sensor **fingerprint** $v_i \in \mathbb{R}^{d_{in}}$

**Goal:** given a *noisy* sensor reading $\tilde{v} = v_i + \varepsilon$ from an unknown cell, recover $p_i$.

The noise is the part that makes this non-trivial: at deployment we never see the clean map fingerprints again.

---

## System overview

![w:1100](figures/fig1_pipeline.png)

At inference time:

1. Run the **query** through the encoder
2. Find the **nearest map cell(s)** in embedding space
3. Return the **pose**, optionally blended over the top-$k$ neighbors

---

## Why learn embeddings, not regress poses directly?

|                                          | Direct regression       | Learned embeddings                        |
|------------------------------------------|-------------------------|-------------------------------------------|
| Model output                             | a single pose value     | a comparable representation               |
| Expressing ambiguity                     | hard                    | natural — multiple near neighbors         |
| Smoothness of the output                 | implicit                | the **training objective itself**         |
| Coupling to pose semantics               | tight (angles, wrap)    | none — pose math lives outside the model  |
| Swap the lookup later                    | requires retraining     | independent of the encoder                |

The encoder learns "**which readings come from similar cells**". The lookup turns that into a pose — and the lookup is replaceable.

---

## The encoder

![bg right:42% w:550](figures/fig2_encoder.png)

A small MLP: $\mathbb{R}^{d_{in}} \rightarrow \mathbb{R}^{d_{emb}}$.

The final **L2 normalize** layer puts every embedding on the unit sphere — so distance in embedding space is just an angle.

Architecture is one parameter in `train.py` — depth, width, activation are all easy to swap.

---

## Training: the Siamese setup

![w:1050](figures/fig3_siamese.png)

Three inputs at training time, **one shared encoder**:

- **Anchor** — a map cell
- **Positive** — same cell (or a neighbor) + noise
- **Negative** — a different cell + noise

The gradient updates a single set of weights $\theta$.

---

## The triplet margin loss

![bg right:50% w:600](figures/fig4_triplet_loss.png)

$$
\mathcal{L} = \max\big(d_{ap}^2 - d_{an}^2 + m,\; 0\big)
$$

- **Pull** positives close to the anchor
- **Push** negatives far from the anchor
- The **margin** $m$ is the safety zone — negatives must be at least $m$ farther than positives

When every triplet satisfies the constraint, the loss is zero.

---

## Inference: from embedding back to pose

For a query $q$:

1. Compute $e_q = f_\theta(q)$
2. Find the **$k$ nearest** map cells in embedding space
3. Blend their poses with weights $w_i \propto \exp(-d_i^2 / \tau)$

- $k = 1$ → hard nearest neighbor
- $k > 1$ → sub-grid resolution (but only when the embedding is smooth — see neighbor-positives)

The blend is done by the `PoseSpace`, so angles and Euclidean coordinates are handled correctly.

---

## The PoseSpace abstraction — the master switch

![w:1050](figures/fig5_pose_space.png)

`POSE_SPACE` is **one line** in `train.py`. Swap it and:

- synthetic-data range adapts ($[0,1]^d$ vs $[0, 2\pi)^d$)
- distance metric adapts (L2 vs circular)
- pose blending adapts (weighted mean vs circular mean)

Pose semantics live **in one place**. The rest of the code is pose-agnostic.

---

## Why the PoseSpace matters — the wraparound trap

A k-NN blend of two angles near the wrap is **silently wrong** with naive arithmetic:

$$\frac{355° + 5°}{2} = 180° \quad \text{✗}$$

Circular mean does the right thing:

$$\bar\theta = \mathrm{atan2}\!\left(\textstyle\sum_i w_i \sin\theta_i,\; \sum_i w_i \cos\theta_i\right) = 0° \quad \text{✓}$$

`AnglePose.weighted_mean` and `AnglePose.distance` use this everywhere — including the **validation metric**, so error numbers on an angular map are honest.

---

## Neighbor-positive sampling

![w:1050](figures/fig6_neighbor_positive.png)

A small upgrade to the positive branch:

- with probability $1 - p$: positive = **anchor** + noise (as before)
- with probability $p$: positive = a **neighboring cell** + noise

We're now telling the encoder: *nearby cells in pose space should embed nearby*, not just *noisy copies of the same cell should embed nearby*.

---

## What this changes in the embedding

![w:1000](figures/fig7_topology.png)

Plain triplet learning gives well-separated clusters with **no topology** — neighboring poses can land anywhere.

Neighbor-positives force the embedding to be **smooth in pose space**. This is the precondition for $k > 1$ blending to actually reduce error: the $k$ nearest cells now really are spatial neighbors.

---

## Validation

A **frozen held-out set** of synthetic queries, evaluated each epoch at multiple noise levels (0.5×, 1.0×, 2.0× the training noise):

- top-1 cell accuracy
- top-k cell accuracy
- mean / median **pose** distance (pose-space aware)

All metrics flow through Keras `logs`, so the training dashboard plots them automatically.

Same seed every epoch → metrics are **comparable across epochs**, not noise.

---

## Modular design summary

Three "master switches" — each one line in `train.py`:

| Switch                       | What it controls                                      |
|------------------------------|-------------------------------------------------------|
| `POSE_SPACE`                 | Euclidean vs angular pose semantics                   |
| `DATA_SOURCE`                | synthetic example vs real `.npy` files                |
| `USE_NEIGHBOR_POSITIVES`     | plain vs neighbor-positive triplet sampling           |

Plus seams for future work — `make_positives` / `make_negatives` hooks for hard-negative mining and other sampling strategies, without touching the rest of the pipeline.

---

<!-- _class: lead -->

## Recap

1. **Encoder** maps sensor → embedding on the unit sphere
2. **Triplet loss** organizes the embedding — same cell together, different cells apart
3. **Neighbor-positives** add topology — neighbors in pose ≈ neighbors in embedding
4. **PoseSpace** is the master switch — pose semantics live in one place
5. **Lookup** ($k$, $\tau$, blending) is replaceable **without** retraining
