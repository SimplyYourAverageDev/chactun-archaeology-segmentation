# Findings

## Task

The project trains a 4-channel multi-label segmentation model for the Chactun archaeology dataset:

- inputs: `3-channel LiDAR visualization + 1-channel CHM`
- labels: `building`, `platform`, `aguada`
- prediction type: three independent sigmoid heads, not softmax multiclass

## Best Model

The strongest completed run in this repository is:

- architecture: `UPerNet + ConvNeXt-Small`
- loss: `BCE + Dice`
- tuned thresholds: `building=0.95`, `platform=0.63`, `aguada=0.48`
- tuned test mean IoU: `0.6714858893931969`

Primary artifact paths:

- [best_val_metrics.json](outputs/upernet_convnext_small_lidar_chm/best_val_metrics.json)
- [thresholds.json](outputs/upernet_convnext_small_lidar_chm/thresholds.json)
- [test_metrics_tuned.json](outputs/upernet_convnext_small_lidar_chm/test_metrics_tuned.json)

## Run Comparison

Bundled runs:

| Run | Notes | Mean IoU |
| --- | --- | ---: |
| `upernet_convnext_small_lidar_chm` | tuned test, best overall | `0.6715` |
| `upernet_convnext_small_focal_tversky_lidar_chm` | tuned test | `0.6634` |
| `upernet_convnext_tiny_lidar_chm` | tuned test | `0.6471` |
| `segformer_b2_lidar_chm` | raw test | `0.6395` |

Autonomous follow-up experiments outside the bundle:

| Run | Notes | Mean IoU |
| --- | --- | ---: |
| `dual_encoder_convnext_small_mbv3_crop320` | tuned test, best new autonomous branch | `0.6553` |
| `upernet_convnext_base_lidar_chm` | tuned test | `0.6569` |
| `upernet_convnext_small_tversky_lidar_chm` | raw test | `0.6431` |

## What Mattered

- Threshold calibration mattered a lot. The models were not well calibrated at a default `0.5` threshold.
- Fixing the stale CHM statistics issue was necessary. Broken cached CHM percentiles could flatten the CHM channel.
- `UPerNet + ConvNeXt-Small` held up better than the architectural churn that followed.
- Bigger or more exotic architectures did not automatically improve results on this dataset.

## Negative Results That Matter

- The asymmetric dual-encoder branch did not beat the incumbent.
- Simple backbone swaps did not produce a large gain.
- A quick TerraTorch or TerraMind integration was not drop-in for this codebase and data layout.

## Important Caveats In The Current Code

- `tune_thresholds.py` reports tuned validation loss with `BCEDiceLoss` even for non-dice checkpoints, so tuned loss values are not loss-consistent for Tversky variants.
- `decode_mask_binary()` still uses a sparsity heuristic that can invert dense masks if a dense foreground tile appears.
- The public train/val split is random rather than class-stratified, which makes the rare `aguada` class noisier than necessary.

## Recommended Next Work

1. Fix the threshold-tuner loss mismatch.
2. Replace the mask-polarity heuristic with explicit mask conventions.
3. Add class-aware split logic or rare-class-aware validation tracking.
4. If pursuing a major architecture change, invest in a proper multimodal adapter rather than another small backbone swap.
5. If the repository is published without checkpoints, keep the logged metrics and the validation comparison archive as the public baseline reference.
