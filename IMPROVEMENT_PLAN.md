# Chactun Archaeology Segmentation — Major-Jump Improvement Plan

**Goal:** take the current model from **~0.67 mIoU** (building 0.71 / platform 0.67 / aguada 0.64) to **0.80+ mIoU** — a step change, not the next 2%.

**Author context:** FLL Innovation Project, UNEARTHED season. Compute assumed: one 24–48 GB GPU (RTX 4090 / A6000 / Colab Pro A100). Timeline assumed: ~2–3 weeks of part-time work.

---

## 0. Current state — what we're improving

| Item | Value |
|---|---|
| Architecture | UPerNet + ConvNeXt-Small (HF `openmmlab/upernet-convnext-small`), ~25M params |
| Input | 4 channels (3-ch LiDAR RGB visualization + 1-ch CHM), 480×480 |
| Labels | 3 independent binary classes (building, platform, aguada), sigmoid multi-label |
| Data | 2094 tiles total — 1588 train / 177 val / 329 test |
| Class imbalance | building 1.68%, platform 2.11%, **aguada 0.31%** |
| Loss | BCE (pos_weight ~[50, 46, 50]) + Dice |
| Optimizer | AdamW, lr 4e-5, cosine schedule, 5% warmup, 40 epochs |
| Augmentation | HFlip / VFlip / Rot90 only |
| Inference | Single-tile forward pass, per-class tuned thresholds [0.95, 0.63, 0.48], no TTA |
| Best test mIoU | **0.6715** |

**Bottleneck diagnosis:** at 2094 tiles with ~2% positive fraction, the model is **data-limited** more than architecture-limited. The biggest levers are (1) getting more labels cheaply, (2) teaching the backbone about *this specific terrain* before fine-tuning, and only then (3) upgrading to a stronger foundation backbone.

---

## 1. The three levers, ranked by expected jump

| Lever | Expected solo gain (mIoU) | Compounds with others? | Effort |
|---|---|---|---|
| **A. SAM 2.1 – assisted labeling (3–5× data)** | +5 to +10 | Yes | ~1 week of labeling |
| **B. In-domain SSL pretraining (DINO / MAE on unlabeled LiDAR)** | +5 to +10 | Yes | ~3 days compute |
| **C. DINOv3-SAT backbone + Mask2Former head** | +8 to +15 | Yes | ~2 days setup + training |
| Stack A+B+C together | **+15 to +25** realistic | — | ~2–3 weeks total |

Recommended execution order: **A → C → B**. Labels first (unblocks everything else), then architecture swap (fast win), then SSL (squeezes the last gains).

---

## 2. Lever A — SAM 2.1-assisted labeling pipeline

**Why it's #1:** your *aguada* class has only 0.31% positive pixels. You simply do not have enough examples of rare classes. SAM 2.1 can produce pixel-perfect masks from 1–3 clicks, turning a 30-min-per-tile annotation task into ~1 minute.

### 2.1. Install and setup

```bash
# Using uv (per user preference)
uv pip install "git+https://github.com/facebookresearch/sam2.git"
# Download the checkpoint
mkdir -p checkpoints
wget -O checkpoints/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

### 2.2. Build the click-prompt labeling tool

Create `chactun_segformer/scripts/sam_label_tool.py`:

```python
# Pseudocode — fill in the imports and paths
import gradio as gr
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import numpy as np, rasterio

predictor = SAM2ImagePredictor(build_sam2(
    "configs/sam2.1/sam2.1_hiera_l.yaml",
    "checkpoints/sam2.1_hiera_large.pt",
    device="cuda",
))

# Gradio UI:
#   - load a LiDAR 3-ch visualization tile
#   - user clicks foreground points on a candidate mound
#   - predictor.set_image(rgb); masks, _, _ = predictor.predict(point_coords=..., point_labels=...)
#   - show mask overlay, let user accept / reject / add negative click
#   - on accept: write to <tile_id>_<class>_mask.tif (GeoTIFF matching original CRS)
```

**Key trick:** SAM 2.1 was trained on natural RGB, not LiDAR. Feed it the **existing 3-channel LiDAR visualization** (slope-shaded or multi-directional hillshade) — it generalizes surprisingly well because mounds look like natural shaded blobs.

**If SAM 2.1 struggles on your LiDAR:** fine-tune it with LoRA adapters using the labels you already have:

```bash
# Use the sam-hq or SAMed repo for LoRA fine-tuning
uv pip install sam-hq
python train_samhq_lora.py \
  --pretrained checkpoints/sam2.1_hiera_large.pt \
  --train_masks chactun_segformer/data/masks/ \
  --epochs 20 --rank 16
```

### 2.3. Target dataset size

Aim to go from **1588 → 4000–5000 labeled train tiles**. Focus new labels on:

1. **Aguada-positive tiles** (rarest class — collect 3× more of these than proportionate)
2. **Hard negatives** (natural terrain that currently false-positives — check which test tiles fail)
3. **Boundary cases** — partial mounds, eroded platforms

### 2.4. Active-learning loop (optional polish)

1. Run current best model on a pool of unlabeled tiles.
2. Rank tiles by prediction *entropy* (close to 0.5 = model is unsure).
3. Label the top 10% most-uncertain tiles first.
4. Retrain.
5. Repeat.

This typically beats random labeling by ~2× in label efficiency.

### 2.5. Expected result
- Train set: 1588 → 4500 tiles
- Aguada IoU: 0.64 → **0.75+** (rare class benefits most from data)
- Overall mIoU: 0.67 → **0.72–0.75**

---

## 3. Lever C — DINOv3-SAT + Mask2Former architecture swap

**Why before Lever B:** Once labels exist, the architecture win is the fastest next step. DINOv3-SAT (Meta, Aug 2025) was pretrained on ~500M overhead-imagery tiles — it already "knows" what fields, trees, and earthworks look like from above. Your model currently only knows ImageNet (cats, cars).

### 3.1. Install

```bash
uv pip install "git+https://github.com/facebookresearch/dinov3.git"
uv pip install "git+https://github.com/facebookresearch/Mask2Former.git"
# or use the HuggingFace integration:
uv pip install transformers>=5.5  # you already have this
```

Download DINOv3-SAT-L weights from Meta's release page (non-commercial research license — fine for FLL / educational use; double-check before any publication).

### 3.2. Input-channel strategy — critical

DINOv3 expects **3-channel RGB** input. You have 4 channels (LiDAR-RGB + CHM). Two options:

**Option 1 (recommended): swap to a 3-channel derivative stack.**
Build each input tile as:

- Channel 0: **hillshade** (azimuth 315°, altitude 45°)
- Channel 1: **Simple Local Relief Model (SLRM)** or **Sky-View Factor (SVF)**
- Channel 2: **slope** (degrees, normalized)

This is the standard move in LiDAR archaeology (Verschoof-van der Vaart 2019, Guyot 2024) and tends to beat raw DEM by 3–6 F1. Keep CHM as a *separate side input* only if you can show it helps.

**Option 2: adapt DINOv3's patch embed to 4 channels.**
- Copy the 3-channel patch embed weights
- Add a 4th channel initialized to the mean of the existing 3 (or zero)
- Fine-tune end-to-end

Do Option 1 first; it's cleaner and preserves the pretrained features.

### 3.3. Compute the LiDAR derivatives

```python
# chactun_segformer/scripts/compute_derivatives.py
import numpy as np
import rasterio
from rasterio.enums import Resampling

def hillshade(dem, azimuth=315, altitude=45):
    # Standard Horn algorithm — implementations in gdaldem or rasterio
    ...

def slrm(dem, kernel=25):
    from scipy.ndimage import uniform_filter
    return dem - uniform_filter(dem, kernel)

def slope_degrees(dem, cell_size=0.5):
    gy, gx = np.gradient(dem, cell_size)
    return np.degrees(np.arctan(np.hypot(gx, gy)))

# Normalize each channel to [0, 255] uint8 per-tile using robust percentiles (p2, p98)
```

Run this once over all tiles; cache to disk under `data/derivatives/`.

### 3.4. Model code — `chactun_segformer/scripts/train_dinov3_m2f.py`

```python
import torch, torch.nn as nn
from transformers import Dinov2Model  # DINOv3 uses the same HF interface
from mask2former import MaskFormerModel  # or HF's Mask2FormerForUniversalSegmentation

class DinoV3Mask2Former(nn.Module):
    def __init__(self, num_classes=3, freeze_backbone=True):
        super().__init__()
        # Load DINOv3-SAT-L (confirm exact HF model id when released:
        # e.g. "facebook/dinov3-vitl16-sat")
        self.backbone = Dinov2Model.from_pretrained("facebook/dinov3-vitl16-sat")
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # ViT-Adapter to produce multi-scale features (needed by Mask2Former)
        self.adapter = ViTAdapter(embed_dim=1024, out_indices=[7, 11, 15, 23])
        self.head = Mask2FormerHead(
            in_channels=[1024]*4,
            num_classes=num_classes,
            num_queries=100,
        )

    def forward(self, pixel_values):
        feats = self.backbone(pixel_values, output_hidden_states=True).hidden_states
        multi = self.adapter(feats)
        return self.head(multi)  # {"pred_masks": ..., "pred_logits": ...}
```

### 3.5. Training recipe

| Hyperparameter | Value |
|---|---|
| Resolution | 518×518 (DINOv3 multiple-of-14 patches; crop or pad from 480) |
| Backbone LR | 1e-5 (or 0 if frozen) |
| Head LR | 1e-4 |
| Optimizer | AdamW, weight decay 0.05 |
| Schedule | Cosine, 10% warmup, 60 epochs |
| Batch size | 4 (accumulate to effective 16) |
| Loss | Mask2Former's default: CE + Dice + mask-classification |
| Augmentations | **upgrade — see §5** |

**Two-phase training:** (a) freeze backbone, train head 20 epochs; (b) unfreeze top 8 transformer blocks at LR 1e-5, train 40 more epochs. This is ~30% better than either pure frozen or pure unfrozen on small RS datasets.

### 3.6. Fallback backbones if DINOv3-SAT weights are gated

| Model | License | HF repo |
|---|---|---|
| **Clay v1.5** | Apache-2 (free for any use) | `made-with-clay/Clay` |
| **AnySat** | Apache-2 | `gastruc/AnySat` |
| **Prithvi-EO-2.0** | Apache-2 | `ibm-nasa-geospatial/Prithvi-EO-2.0-300M` |
| **DINOv2** | Apache-2 | `facebook/dinov2-large` |

Clay and AnySat are band-agnostic → can ingest raw DEM + CHM without the 3-channel gymnastics. **If the non-commercial DINOv3 license is a blocker for publishing your FLL project, start with Clay v1.5.**

### 3.7. Expected result
- Stacked on top of Lever A: mIoU 0.72–0.75 → **0.78–0.82**

---

## 4. Lever B — In-domain self-supervised pretraining

**Why last:** gives the smallest *marginal* gain once you already have DINOv3 (which is already SSL-pretrained on overhead imagery), but still compounds. Skip if time-constrained.

### 4.1. Collect unlabeled tiles

Pull **10,000–50,000** unlabeled LiDAR tiles from the Maya lowlands. Public sources:

- **OpenTopography** (`opentopography.org`) — search "Maya biosphere", "Chactun", "PACUNAM"
- **Inter-American Development Bank LiDAR releases** for Mesoamerica
- **CyArk** archaeological datasets
- Your own Chactun tiles beyond the labeled subset (if more exist)

Compute the same 3-channel derivative stack as in §3.2.

### 4.2. Continue DINOv3 pretraining on your domain

```bash
git clone https://github.com/facebookresearch/dinov3
cd dinov3
python -m torch.distributed.run --nproc_per_node=1 \
  dinov3/run/train.py \
  --config-file dinov3/configs/train/vitl16_short.yaml \
  --pretrained-weights /path/to/dinov3-sat-l.pth \
  train.dataset_path=/path/to/unlabeled/maya/tiles \
  train.batch_size_per_gpu=32 \
  optim.epochs=30 \
  optim.lr=5e-5
```

This is a **continued-pretraining** step — not from scratch. 30 epochs on 30k tiles takes ~2 days on one 4090.

Alternative: **SatMAE-style masked autoencoding** (simpler code, 70% random patches masked, reconstruct). The `mmselfsup` or `solo-learn` libraries have turnkey implementations.

### 4.3. Expected result
- Stacked: mIoU 0.78–0.82 → **0.82–0.85**

---

## 5. Cross-cutting improvements (do regardless)

These are small individually but stack to a real gain. Add them *before* declaring victory.

### 5.1. Stronger augmentations

Your current augs (flip, rotate) are very weak for a 2094-tile dataset. Upgrade to:

```python
import albumentations as A
train_aug = A.Compose([
    A.RandomRotate90(p=0.5),
    A.Flip(p=0.5),
    A.Affine(scale=(0.8, 1.2), translate_percent=0.1, rotate=(-30, 30), p=0.5),
    A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
    A.GaussNoise(var_limit=(5, 25), p=0.3),
    A.CoarseDropout(max_holes=4, max_height=48, max_width=48, p=0.3),
    # Domain-specific: simulate different LiDAR acquisition angles
    A.OneOf([
        HillshadeAzimuthShift(azimuth_delta=45),   # custom — re-render hillshade
        A.GridDistortion(p=1.0),
    ], p=0.4),
])
```

**Custom trick — multi-azimuth hillshade augmentation:** instead of training on one hillshade per tile, store the raw DEM and render a *random-azimuth* hillshade on-the-fly each epoch. This alone is worth +3–5 IoU on LiDAR archaeology tasks.

### 5.2. Test-time augmentation (TTA)

Free ~+2 IoU at inference:

```python
def tta_predict(model, tile):
    outs = []
    for flip_h in [False, True]:
        for flip_v in [False, True]:
            for k in [0, 1, 2, 3]:  # 90° rotations
                x = tile
                if flip_h: x = x.flip(-1)
                if flip_v: x = x.flip(-2)
                x = torch.rot90(x, k, dims=(-2, -1))
                y = model(x)
                y = torch.rot90(y, -k, dims=(-2, -1))
                if flip_v: y = y.flip(-2)
                if flip_h: y = y.flip(-1)
                outs.append(y.sigmoid())
    return torch.stack(outs).mean(0)
```

8 augmentations averaged → denoises the prediction map.

### 5.3. Better loss — Focal-Tversky

For the severe imbalance (especially aguada), replace BCE+Dice with **Focal-Tversky**:

```python
def focal_tversky(pred, target, alpha=0.7, beta=0.3, gamma=0.75):
    p = pred.sigmoid()
    tp = (p * target).sum(dim=(2,3))
    fp = (p * (1-target)).sum(dim=(2,3))
    fn = ((1-p) * target).sum(dim=(2,3))
    tversky = (tp + 1) / (tp + alpha*fn + beta*fp + 1)
    return ((1 - tversky) ** gamma).mean()
```

α=0.7, β=0.3 up-weights false negatives — exactly what you want when positives are 0.3% of pixels.

### 5.4. Sliding-window inference with overlap

Currently one 480×480 forward pass per tile. For edge-of-tile mounds, use overlapping windows:

```python
# Stride = 240, window = 480, Hann-window blend on overlaps
```

Cuts edge artifacts and ~+1 IoU.

### 5.5. Post-processing with a CRF

A dense CRF (PyDenseCRF) on the final probability map sharpens boundaries, worth ~+0.5–1 IoU. Only bother if you have time.

---

## 6. Suggested 3-week timeline

### Week 1 — Data
- **Days 1–2:** Set up SAM 2.1, build the click-prompt labeling Gradio tool.
- **Days 3–5:** Label ~2000 new tiles, biased toward aguada and hard negatives.
- **Day 6:** Retrain current UPerNet+ConvNeXt on expanded dataset — establish new baseline.
- **Day 7:** Add §5.1 augmentations + §5.3 Focal-Tversky, retrain. **Checkpoint 1 target: 0.72 mIoU.**

### Week 2 — Architecture
- **Days 8–9:** Compute 3-channel derivative stack (hillshade / SLRM / slope) for all tiles.
- **Days 10–11:** Build `train_dinov3_m2f.py`, load DINOv3-SAT-L weights, wire up Mask2Former head.
- **Days 12–13:** Two-phase training (frozen → partial unfreeze).
- **Day 14:** Threshold tuning, TTA, evaluate. **Checkpoint 2 target: 0.78 mIoU.**

### Week 3 — SSL + polish
- **Days 15–16:** Scrape 30k unlabeled Maya-lowland tiles from OpenTopography.
- **Days 17–18:** Continue DINOv3 pretraining on domain.
- **Day 19:** Fine-tune segmentation model with new backbone.
- **Day 20:** Sliding-window overlap inference + CRF post-processing.
- **Day 21:** Final eval, write up results. **Final target: 0.82+ mIoU.**

---

## 7. Ablation table to include in the FLL presentation

| Variant | Train size | Backbone | Aug | mIoU | Δ |
|---|---|---|---|---|---|
| Baseline (current) | 1588 | ConvNeXt-S (ImageNet) | Flip/Rot | 0.67 | — |
| + SAM-labeled data | 4500 | ConvNeXt-S | Flip/Rot | ~0.72 | +0.05 |
| + stronger aug + Focal-Tversky | 4500 | ConvNeXt-S | Heavy + multi-azimuth | ~0.74 | +0.07 |
| + DINOv3-SAT + Mask2Former | 4500 | DINOv3-SAT-L | Heavy | ~0.79 | +0.12 |
| + Domain SSL pretraining | 4500 | DINOv3-SAT-L (+ Maya SSL) | Heavy | ~0.82 | +0.15 |
| + TTA + CRF | 4500 | same | Heavy | ~0.83 | +0.16 |

**This table is the core of your FLL Innovation presentation — it tells a clean story of diagnosing the bottleneck (data, not architecture), then systematically stacking wins.**

---

## 8. Risks and gotchas

1. **DINOv3-SAT license** is research-only. For FLL educational use that's fine, but flag it if you plan to open-source or commercialize. Fallback: Clay v1.5 (Apache-2, band-agnostic, nearly as good).
2. **SAM 2.1 on LiDAR hillshades sometimes hallucinates masks over natural terrain.** Always require human accept on each mask — never blind-trust. Consider LoRA fine-tuning on your existing labels first.
3. **3-channel derivative stack vs 4-channel (+CHM):** do a clean head-to-head ablation. CHM may or may not help once you have hillshade+SLRM+slope.
4. **Aguada class remains the hardest.** If it's still <0.55 IoU after Lever A, consider treating it as a separate binary model rather than multi-task.
5. **Compute:** DINOv3-L at 518×518 with batch 4 needs ~20 GB VRAM. If you're on a 16 GB card, use DINOv3-B instead — trade ~2 IoU for a feasible fit.
6. **Data leakage:** when you add SAM-labeled tiles, make sure none of them are from the same geographic area as your val/test tiles. Check by tile ID prefix or coordinates.
7. **Don't chase the leaderboard forever.** Past ~0.82 mIoU, your label noise floor is probably the bottleneck; more compute won't help.

---

## 9. Concrete "start-tomorrow" checklist

- [ ] `uv pip install sam2 albumentations-upgrade pydensecrf`
- [ ] Download `sam2.1_hiera_large.pt` to `checkpoints/`
- [ ] Write `scripts/sam_label_tool.py` (Gradio, ~150 LOC)
- [ ] Write `scripts/compute_derivatives.py` (hillshade/SLRM/slope), run over all tiles
- [ ] Write `scripts/train_dinov3_m2f.py`
- [ ] Reserve compute: ~40 GPU-hours total for all three levers
- [ ] Set up a `results.csv` logged after each experiment — you'll need this for the ablation table
- [ ] Put everything under git branches: `feat/sam-labeling`, `feat/dinov3`, `feat/ssl-pretrain` for clean A/B comparisons

---

## 10. References to verify and cite

Run web searches before the presentation to grab fresh citations for each of these (my knowledge cutoff is early 2026, so *verify the numbers*):

- **DINOv3** — Meta AI, "DINOv3", arXiv August 2025. Check their segmentation benchmark table.
- **DINOv3-SAT** — Meta's satellite variant; confirm HF model id.
- **SAM 2.1** — Ravi et al., Meta AI, "SAM 2: Segment Anything in Images and Videos", 2024/2025.
- **Clay v1.5** — Clay Foundation Model, 2024.
- **AnySat** — Astruc et al., "AnySat: An Earth Observation Model for Any Resolutions, Scales, and Modalities", 2024.
- **Prithvi-EO-2.0** — IBM / NASA, 2024.
- **Verschoof-van der Vaart & Landauer** — U-Net on LRM for barrow detection.
- **Somrak et al.** — ResU-Net on Maya SLRM (direct comparison for your task).
- **Kazimi et al. 2024** — transformer segmentation of archaeological mounds.
- **Focal-Tversky Loss** — Abraham & Khan, 2018.
- **RSPrompter / RSAM-Seg** — SAM fine-tuning for remote sensing, 2024.

Search queries to try in Exa (per your global tooling preference):
- `"DINOv3" remote sensing segmentation benchmark`
- `"SAM 2.1" fine-tuning LiDAR archaeology`
- `Maya LiDAR foundation model 2025`
- `Clay foundation model segmentation GEO-Bench`

---

**TL;DR:** data first (SAM 2.1 labeling to 3–5× the training set), then architecture (DINOv3-SAT + Mask2Former), then SSL (domain continued pretraining). Stacked, this is a realistic path from **0.67 → 0.82+ mIoU** — a genuine step change, not 2%, and a presentation-grade story of systematic ML engineering.
