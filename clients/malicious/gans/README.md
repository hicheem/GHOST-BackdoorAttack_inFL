# GHOST — GAN Implementations

> Part of the **[GHOST](../../../README.md)** official implementation.

Each attack that requires synthetic data has its own GAN class, all inheriting from `BaseGAN`.

---

## `GhostDualD_GAN` — `ghost_duald_gan.py`

Used by **`ghost`** (DualD + anticipation) and **`ghost_dualGAN`** (DualD only).

**Two-phase training:**

### Phase 1 — Conditional dual-discriminator (local data classes)
Trains a conditional generator against **two feedback sources in parallel**:
- A local discriminator (`netD`) trained on the client's own data — real/fake + class conditioning.
- The frozen global model (`netGM`) used as a classifier — generator loss includes CE loss on predicted class and an L2 feature-norm regularisation term (`lfs`).

Generator loss: `L_D + α · L_CE(GM) + β · L_fs`

### Phase 2 — Global-model-only (missing classes)
Triggered when the client is missing some classes (non-IID) **or** when `use_only_gm=True` (`ghost_GM_GAN` variant).  
The local discriminator is dropped; only the frozen global model guides the generator via CE loss and cosine annealing LR schedule.

> In both phases the global model is **frozen** — only the generator (and local discriminator in phase 1) are updated.

---

## `ghost_GM_GAN` mode

Activated via `use_only_gm=True` (handled by the same `GhostDualD_GAN` class).  
Phase 1 is skipped entirely — training runs only with global-model feedback. `gan_alpha`/`gan_beta` are adjusted to `0.9`/`0.1` to give more weight to the global model signal.

---

## `PisbaGAN` — `pisba_gan.py`

Used by **`pisba`**.

Unconditional generator trained with **global model feedback only** (frozen). No local discriminator.

**Generator loss combines four terms:**
| Term | Purpose |
|------|---------|
| `L_auth` | Maximise the model's class confidence on generated samples |
| `L_feat` | L2 feature-norm regularisation (same as Ghost phase 2) |
| `L_entropy` | Entropy over the marginal class distribution — encourages class diversity |
| `L_mode` | Mode-seeking term — pushes different noise inputs to produce different outputs |

> The global model is **frozen** throughout.

---

## `BadSflGAN` — `badsfl_gan.py`

Used by **`badsfl`**.

Standard unconditional GAN where the **global model itself acts as the discriminator**, with its classification head replaced by a binary real/fake head (2 outputs).

- The replaced head weights are preserved across rounds (saved before cloning the global model, restored after).
- Both discriminator (global model + binary head) and generator are **updated** each round — unlike Ghost/PISBA where the global model is frozen.

**Training:** standard alternating GAN steps with cross-entropy loss on real/fake labels.

---

## Summary

| Class | Attack(s) | Local D | Global Model | GM frozen |
|-------|-----------|---------|--------------|-----------|
| `GhostDualD_GAN` | `ghost`, `ghost_dualGAN` | ✅ Phase 1 | ✅ Both phases | ✅ |
| `GhostDualD_GAN` (`use_only_gm`) | `ghost_GM_GAN`, `ghost_GM_GAN_wancpt` | ❌ | ✅ | ✅ |
| `PisbaGAN` | `pisba` | ❌ | ✅ | ✅ |
| `BadSflGAN` | `badsfl` | ❌ (GM as D) | ✅ (as D, fine-tuned) | ❌ |
