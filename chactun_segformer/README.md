# Chactun Segmentation

This project trains 4-channel semantic segmentation models on the Chactun dataset:

- inputs: `3x LiDAR visualizations + 1x CHM`
- targets: `building`, `platform`, `aguada`
- task type: multi-label segmentation with 3 sigmoid heads

Currently supported pretrained architectures:

- `segformer` via `SegFormerForSemanticSegmentation`
- `upernet` via `UperNetForSemanticSegmentation` with a ConvNeXt backbone

The implementation is adapted to the actual ZIP contents in `/root`:

- `Chactun_ML_ready_lidar.zip` extracts to `lidar/tile_<id>_lidar.tif`
- `Chactun_ML_ready_CHM.zip` extracts to `CHM/tile_<id>_CHM.tif`
- `Chactun_ML_ready_masks.zip` extracts to separate mask files:
  - `masks/tile_<id>_mask_building.tif`
  - `masks/tile_<id>_mask_platform.tif`
  - `masks/tile_<id>_mask_aguada.tif`

## Environment

Create the environment with `uv`:

```bash
cd /root/chactun_segformer
uv venv --python 3.11
source .venv/bin/activate
uv sync
```

Check GPU visibility:

```bash
uv run python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    print("bf16:", torch.cuda.is_bf16_supported())
PY
```

## Unpack data

```bash
uv run python scripts/unpack_chactun.py \
  --zip-root /root \
  --out-root /root/chactun
```

That creates:

```text
/root/chactun/
  lidar/
  CHM/
  masks/
  outputs/
```

## Inspect one tile

```bash
uv run python scripts/inspect_one_tile.py --data-root /root/chactun --tile-id 0
```

This prints shapes, value ranges, mask sparsity, and overlap counts. It also saves a visual check to:

- `/root/chactun/outputs/inspect_tile_0.png`

## Train

Current best completed run as of 2026-04-07:

```bash
uv run python scripts/train_segformer_chactun.py \
  --data-root /root/chactun \
  --out-dir /root/chactun/outputs/upernet_convnext_small_lidar_chm \
  --model-type upernet \
  --model-name openmmlab/upernet-convnext-small \
  --epochs 40 \
  --batch-size 8 \
  --grad-accum 1 \
  --lr 4e-5 \
  --loss-type bce_dice \
  --patience 6 \
  --num-workers 12 \
  --prefetch-factor 6 \
  --persistent-workers \
  --log-every 100 \
  --num-visualizations 4 \
  --force-recompute-stats \
  --concise-logs
```

That run currently has the strongest tuned test result:

- `mean_iou = 0.6714858893931969`

Recommended next experiment:

```bash
uv run python scripts/train_segformer_chactun.py \
  --data-root /root/chactun \
  --out-dir /root/chactun/outputs/upernet_convnext_base_lidar_chm \
  --model-type upernet \
  --model-name openmmlab/upernet-convnext-base \
  --epochs 40 \
  --batch-size 8 \
  --grad-accum 1 \
  --lr 4e-5 \
  --loss-type bce_dice \
  --patience 6 \
  --num-workers 12 \
  --prefetch-factor 6 \
  --persistent-workers \
  --log-every 100 \
  --num-visualizations 4 \
  --force-recompute-stats \
  --concise-logs
```

Other preserved comparison runs:

- `/root/chactun/outputs/segformer_b2_lidar_chm`
- `/root/chactun/outputs/upernet_convnext_tiny_lidar_chm`
- `/root/chactun/outputs/upernet_convnext_small_lidar_chm`
- `/root/chactun/outputs/upernet_convnext_small_focal_tversky_lidar_chm`

Training now writes detailed progress logs to:

- `/root/chactun/outputs/segformer_b2_lidar_chm/train.log`
- `/root/chactun/outputs/segformer_b2_lidar_chm/train_metrics.jsonl`
- `/root/chactun/outputs/segformer_b2_lidar_chm/log.csv`
- `/root/chactun/outputs/segformer_b2_lidar_chm/best_val_metrics.json`

By default the terminal output is rendered with `rich`:

- configuration table at startup
- dataset/statistics table before training
- per-epoch progress bar with loss and LR
- formatted epoch summary tables
- formatted best-validation summary table
- formatted final test metrics table

For long runs where terminal verbosity matters more than live formatting, add:

```bash
--concise-logs
```

That keeps the file logs the same, but suppresses:

- `tqdm` dataset/eval progress
- Rich training progress bars
- Rich summary tables

and emits only the timestamped `train.log` lines plus a compact final JSON line.

Loss choices supported by the trainer:

- `--loss-type bce_dice`
- `--loss-type bce_tversky`
- `--loss-type bce_focal_tversky`

Whenever a new best checkpoint is found, the trainer also saves validation-set visualizations to:

- `/root/chactun/outputs/segformer_b2_lidar_chm/visualization/`

Each image contains:

- LiDAR base image
- ground-truth overlay
- prediction overlay

Useful live views:

```bash
tail -f /root/chactun/outputs/segformer_b2_lidar_chm/train.log
```

```bash
tail -f /root/chactun/outputs/segformer_b2_lidar_chm/train_metrics.jsonl
```

If you hit OOM:

1. Lower `--batch-size` from `4` to `2`
2. Raise `--grad-accum` to `4`
3. Lower `--num-workers` from `8` to `4`

## Tune thresholds

After training, tune per-class thresholds on the validation set:

```bash
uv run python scripts/tune_thresholds.py \
  --data-root /root/chactun \
  --run-dir /root/chactun/outputs/segformer_b2_lidar_chm
```

This writes:

- `thresholds.json`
- `val_metrics_tuned.json`

The tuner now does a two-stage search:

- coarse sweep from `0.10` to `0.90`
- fine sweep around the best coarse threshold

You can feed tuned thresholds back into future training/evaluation runs:

```bash
uv run python scripts/train_segformer_chactun.py \
  --data-root /root/chactun \
  --out-dir /root/chactun/outputs/segformer_b2_lidar_chm \
  --thresholds-json /root/chactun/outputs/segformer_b2_lidar_chm/thresholds.json
```

## Demo

Launch a Gradio browser for the validation split of the current best run:

```bash
uv run python demo.py
```

If checkpoints are not committed in the public repository, point `--run-dir` at a local training output directory that contains `best_model.pt`.

Useful variants:

```bash
uv run python demo.py --run-dir /root/chactun/outputs/segformer_b2_lidar_chm
```

```bash
uv run python demo.py --smoke-test
```

The demo shows:

- LiDAR RGB
- CHM heatmap
- ground-truth overlay
- thresholded prediction overlay
- per-class probability panels for the validation tile

## Export Validation Comparisons

Create a zipped archive containing matched validation overlays and model predictions for every validation tile:

```bash
uv run python scripts/export_val_comparisons.py \
  --run-dir /path/to/run_dir_with_best_model_pt
```

This writes a zip archive with:

- `ground_truth/tile_XXXX_ground_truth.jpg`
- `prediction/tile_XXXX_prediction.jpg`
- `index.csv`

## Notes

- The CHM is resized from `240x240` to `480x480` before stacking with LiDAR.
- The masks are treated as three independent binary targets, not one softmax map.
- The original historical split is preserved when tile IDs `0..1764` and `1765..2093` are present.
- The trainer and inspector accept either `CHM/` or `chm/` directories and either `*_CHM.tif` or `*_chm.tif` filenames.
- Cached dataset statistics are versioned. Older cached `stats.json` files are automatically recomputed if they contain invalid CHM clipping ranges.
