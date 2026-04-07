# Chactun Archaeology Segmentation

This repository is the cleaned public-facing version of the Chactun archaeology segmentation work.

It contains:

- training and evaluation code in `chactun_segformer/`
- experiment summaries and metrics in `outputs/`
- a project-level findings summary in `FINDINGS.md`
- a zipped validation comparison archive in `artifacts/`

It intentionally does not need a checked-in virtualenv. Large local-only files such as `.venv/`, raw data archives, and heavyweight model checkpoints are excluded from version control.

## Project Layout

```text
chactun_segformer/
  demo.py
  README.md
  pyproject.toml
  scripts/
outputs/
  segformer_b2_lidar_chm/
  upernet_convnext_tiny_lidar_chm/
  upernet_convnext_small_lidar_chm/
  upernet_convnext_small_focal_tversky_lidar_chm/
artifacts/
  chactun_best_val_comparisons.zip
FINDINGS.md
```

## Start Here

1. Read [FINDINGS.md](FINDINGS.md).
2. Read [chactun_segformer/README.md](chactun_segformer/README.md).
3. Put the unpacked dataset at a local path such as `/root/chactun`, or pass `--data-root` explicitly.

## Quickstart

```bash
cd chactun_segformer
uv sync
```

Demo browser:

```bash
uv run python demo.py --run-dir /path/to/run_dir_with_best_model_pt
```

If you only want to inspect model behavior without a local checkpoint, use `artifacts/chactun_best_val_comparisons.zip`.

Validation comparison export:

```bash
uv run python scripts/export_val_comparisons.py --run-dir /path/to/run_dir_with_best_model_pt
```

Training:

```bash
uv run python scripts/train_segformer_chactun.py --help
```

Threshold tuning:

```bash
uv run python scripts/tune_thresholds.py --help
```

## Current Best Result

- model: `UPerNet + ConvNeXt-Small`
- loss: `BCE + Dice`
- tuned test mean IoU: `0.6714858893931969`
- tuned thresholds: `building=0.95`, `platform=0.63`, `aguada=0.48`

See [outputs/upernet_convnext_small_lidar_chm/test_metrics_tuned.json](outputs/upernet_convnext_small_lidar_chm/test_metrics_tuned.json).
