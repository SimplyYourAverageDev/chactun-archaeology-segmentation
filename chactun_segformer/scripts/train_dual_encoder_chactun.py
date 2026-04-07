import argparse
import json
import time
from pathlib import Path

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from train_segformer_chactun import (
    CLASS_NAMES,
    append_jsonl,
    build_criterion,
    build_index,
    compute_iou_stats,
    compute_stats,
    configure_external_progress,
    gpu_memory_gb,
    json_default,
    label_maps,
    log_message,
    make_splits,
    maybe_render_best_checkpoint_summary,
    maybe_render_epoch_summary,
    maybe_render_kv_table,
    now_ts,
    read_chm,
    read_lidar,
    read_mask_stack,
    seed_everything,
    seed_worker,
)


def default_thresholds():
    return (0.5, 0.5, 0.5)


class ChactunDualEncoderDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        stats: dict,
        train: bool,
        crop_size: int,
    ):
        self.rows = rows
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        self.lidar_mean = mean[:3]
        self.lidar_std = std[:3]
        self.chm_mean = mean[3:4]
        self.chm_std = std[3:4]
        self.chm_p1 = float(stats["chm_p1"])
        self.chm_p99 = float(stats["chm_p99"])
        self.train = train
        self.crop_size = crop_size

        self.shared_aug = None
        self.rgb_aug = None
        if train:
            self.shared_aug = A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.Affine(
                        scale=(0.9, 1.1),
                        translate_percent=(-0.05, 0.05),
                        rotate=(-15, 15),
                        shear=(-6, 6),
                        interpolation=1,
                        mask_interpolation=0,
                        p=0.35,
                    ),
                ],
                additional_targets={"chm": "image"},
            )
            self.rgb_aug = A.Compose(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.35),
                    A.GaussNoise(std_range=(0.01, 0.04), p=0.2),
                ]
            )

    def maybe_crop_train_patch(
        self,
        lidar: np.ndarray,
        chm: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.train:
            return lidar, chm, mask

        crop_size = self.crop_size
        height, width = mask.shape[:2]
        if crop_size >= min(height, width):
            return lidar, chm, mask

        chosen_center = None
        if np.random.rand() < 0.8:
            candidate_classes = []
            if mask[..., 2].max() > 0.5:
                candidate_classes.extend([2, 2, 2])
            if mask[..., 1].max() > 0.5:
                candidate_classes.extend([1, 1])
            if candidate_classes:
                class_idx = candidate_classes[np.random.randint(len(candidate_classes))]
                ys, xs = np.where(mask[..., class_idx] > 0.5)
                if len(ys) > 0:
                    point_idx = np.random.randint(len(ys))
                    chosen_center = (int(ys[point_idx]), int(xs[point_idx]))

        if chosen_center is None:
            top = np.random.randint(0, height - crop_size + 1)
            left = np.random.randint(0, width - crop_size + 1)
        else:
            jitter = crop_size // 6
            cy = chosen_center[0] + np.random.randint(-jitter, jitter + 1)
            cx = chosen_center[1] + np.random.randint(-jitter, jitter + 1)
            top = int(np.clip(cy - crop_size // 2, 0, height - crop_size))
            left = int(np.clip(cx - crop_size // 2, 0, width - crop_size))

        bottom = top + crop_size
        right = left + crop_size
        return lidar[top:bottom, left:right], chm[top:bottom, left:right], mask[top:bottom, left:right]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        lidar = read_lidar(row["lidar"])
        chm = read_chm(row["chm"])
        mask = read_mask_stack(row["mask_paths"])

        chm = np.clip(chm, self.chm_p1, self.chm_p99)
        chm = (chm - self.chm_p1) / max(self.chm_p99 - self.chm_p1, 1e-6)
        lidar, chm, mask = self.maybe_crop_train_patch(lidar, chm, mask)

        if self.shared_aug is not None:
            transformed = self.shared_aug(image=lidar, chm=chm, mask=mask)
            lidar = transformed["image"]
            chm = transformed["chm"]
            mask = transformed["mask"]
            lidar = self.rgb_aug(image=lidar)["image"]

        lidar = (lidar - self.lidar_mean) / np.maximum(self.lidar_std, 1e-6)
        chm = (chm - self.chm_mean) / np.maximum(self.chm_std, 1e-6)

        lidar = np.transpose(lidar, (2, 0, 1)).astype(np.float32)
        chm = np.transpose(chm, (2, 0, 1)).astype(np.float32)
        mask = np.transpose(mask, (2, 0, 1)).astype(np.float32)

        return {
            "lidar_values": torch.from_numpy(lidar),
            "chm_values": torch.from_numpy(chm),
            "labels": torch.from_numpy(mask),
            "tile_id": row["tile_id"],
        }


def compute_sample_weights(rows: list[dict], show_progress: bool = True) -> list[float]:
    presence = []
    for row in tqdm(rows, desc="Sampler scan", disable=not show_progress):
        mask = read_mask_stack(row["mask_paths"])
        presence.append(mask.reshape(-1, mask.shape[-1]).max(axis=0))

    presence = np.asarray(presence, dtype=np.float32)
    class_presence = np.clip(presence.mean(axis=0), 1e-6, 1.0)
    inverse_freq = 1.0 / class_presence
    inverse_freq = inverse_freq / inverse_freq.min()

    weights = 1.0 + presence @ inverse_freq
    return weights.astype(np.float64).tolist()


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GatedFusionBlock(nn.Module):
    def __init__(self, rgb_channels: int, chm_channels: int, out_channels: int):
        super().__init__()
        self.rgb_proj = ConvBNAct(rgb_channels, out_channels, kernel_size=1)
        self.chm_proj = ConvBNAct(chm_channels, out_channels, kernel_size=1)
        self.gate = nn.Sequential(
            ConvBNAct(out_channels * 2, out_channels, kernel_size=1),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out = ConvBNAct(out_channels, out_channels, kernel_size=3)

    def forward(self, rgb: torch.Tensor, chm: torch.Tensor) -> torch.Tensor:
        if chm.shape[-2:] != rgb.shape[-2:]:
            chm = F.interpolate(chm, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        rgb = self.rgb_proj(rgb)
        chm = self.chm_proj(chm)
        gate = self.gate(torch.cat([rgb, chm], dim=1))
        return self.out(rgb + gate * chm)


class DualEncoderFPN(nn.Module):
    def __init__(
        self,
        rgb_encoder_name: str,
        chm_encoder_name: str,
        decoder_dim: int = 192,
        dropout: float = 0.1,
        pretrained: bool = True,
    ):
        super().__init__()
        self.rgb_encoder = timm.create_model(
            rgb_encoder_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.chm_encoder = timm.create_model(
            chm_encoder_name,
            pretrained=pretrained,
            in_chans=1,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )

        rgb_channels = self.rgb_encoder.feature_info.channels()
        chm_channels = self.chm_encoder.feature_info.channels()
        fused_channels = [128, 192, 256, 384]

        self.fusions = nn.ModuleList(
            [
                GatedFusionBlock(rgb_c, chm_c, out_c)
                for rgb_c, chm_c, out_c in zip(rgb_channels, chm_channels, fused_channels, strict=True)
            ]
        )
        self.laterals = nn.ModuleList([ConvBNAct(c, decoder_dim, 1) for c in fused_channels])
        self.refines = nn.ModuleList([ConvBNAct(decoder_dim, decoder_dim, 3) for _ in fused_channels])
        self.head = nn.Sequential(
            ConvBNAct(decoder_dim * len(fused_channels), decoder_dim, 3),
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_dim, len(CLASS_NAMES), kernel_size=1),
        )
        self.aux_head = nn.Conv2d(fused_channels[-1], len(CLASS_NAMES), kernel_size=1)

    def forward(self, lidar: torch.Tensor, chm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_features = self.rgb_encoder(lidar)
        chm_features = self.chm_encoder(chm)
        fused = [block(rgb, height) for block, rgb, height in zip(self.fusions, rgb_features, chm_features, strict=True)]

        pyramids = [None] * len(fused)
        current = self.laterals[-1](fused[-1])
        pyramids[-1] = self.refines[-1](current)
        for idx in range(len(fused) - 2, -1, -1):
            lateral = self.laterals[idx](fused[idx])
            current = F.interpolate(current, size=lateral.shape[-2:], mode="bilinear", align_corners=False) + lateral
            pyramids[idx] = self.refines[idx](current)

        target_hw = pyramids[0].shape[-2:]
        concat = torch.cat(
            [
                pyramids[0],
                *[
                    F.interpolate(feature, size=target_hw, mode="bilinear", align_corners=False)
                    for feature in pyramids[1:]
                ],
            ],
            dim=1,
        )
        logits = self.head(concat)
        aux_logits = self.aux_head(fused[-1])
        return logits, aux_logits


@torch.no_grad()
def evaluate_dual_encoder(
    model: DualEncoderFPN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    thresholds=(0.5, 0.5, 0.5),
    show_progress: bool = True,
):
    model.eval()
    total_loss = 0.0
    total_n = 0
    inter_sum = np.zeros(3, dtype=np.float64)
    union_sum = np.zeros(3, dtype=np.float64)

    for batch in tqdm(loader, desc="Eval", leave=False, disable=not show_progress):
        lidar = batch["lidar_values"].to(device, non_blocking=True)
        chm = batch["chm_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        lidar = lidar.contiguous(memory_format=torch.channels_last)
        chm = chm.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, aux_logits = model(lidar, chm)
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            aux_logits = F.interpolate(aux_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = criterion(logits, labels) + 0.3 * criterion(aux_logits, labels)

        total_loss += loss.item() * lidar.size(0)
        total_n += lidar.size(0)
        inter, union = compute_iou_stats(logits, labels, thresholds)
        inter_sum += inter
        union_sum += union

    per_class_iou = (inter_sum + 1e-6) / (union_sum + 1e-6)
    return {
        "loss": total_loss / max(total_n, 1),
        "building_iou": float(per_class_iou[0]),
        "platform_iou": float(per_class_iou[1]),
        "aguada_iou": float(per_class_iou[2]),
        "mean_iou": float(per_class_iou.mean()),
    }


@torch.no_grad()
def tune_thresholds_dual_encoder(
    model: DualEncoderFPN,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    show_progress: bool = True,
) -> dict:
    model.eval()
    probs_by_class = [[] for _ in CLASS_NAMES]
    targets_by_class = [[] for _ in CLASS_NAMES]

    for batch in tqdm(loader, desc="Collect probs", leave=False, disable=not show_progress):
        lidar = batch["lidar_values"].to(device, non_blocking=True)
        chm = batch["chm_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        lidar = lidar.contiguous(memory_format=torch.channels_last)
        chm = chm.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, _ = model(lidar, chm)
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits).cpu().numpy()
        targets = labels.cpu().numpy()
        for class_idx in range(len(CLASS_NAMES)):
            probs_by_class[class_idx].append(probs[:, class_idx].reshape(-1))
            targets_by_class[class_idx].append(targets[:, class_idx].reshape(-1))

    coarse_grid = np.arange(0.05, 0.951, 0.05)
    thresholds = {}
    details = {}
    for class_idx, class_name in enumerate(CLASS_NAMES):
        probs = np.concatenate(probs_by_class[class_idx])
        targets = np.concatenate(targets_by_class[class_idx]) > 0.5

        best_thr = 0.5
        best_iou = -1.0
        for thr in coarse_grid:
            preds = probs >= thr
            inter = np.logical_and(preds, targets).sum()
            union = np.logical_or(preds, targets).sum()
            iou = float((inter + 1e-6) / (union + 1e-6))
            if iou > best_iou:
                best_iou = iou
                best_thr = float(thr)

        fine_low = max(0.01, best_thr - 0.08)
        fine_high = min(0.99, best_thr + 0.08)
        fine_grid = np.arange(fine_low, fine_high + 1e-9, 0.01)
        fine_best_thr = best_thr
        fine_best_iou = best_iou
        for thr in fine_grid:
            preds = probs >= thr
            inter = np.logical_and(preds, targets).sum()
            union = np.logical_or(preds, targets).sum()
            iou = float((inter + 1e-6) / (union + 1e-6))
            if iou > fine_best_iou:
                fine_best_iou = iou
                fine_best_thr = float(thr)

        thresholds[class_name] = round(fine_best_thr, 4)
        details[class_name] = {
            "coarse_best_threshold": float(best_thr),
            "coarse_best_iou": float(best_iou),
            "fine_search_range": [round(fine_low, 2), round(fine_high, 2)],
            "fine_best_threshold": float(fine_best_thr),
            "fine_best_iou": float(fine_best_iou),
        }

    return {
        "building": thresholds["building"],
        "platform": thresholds["platform"],
        "aguada": thresholds["aguada"],
        "search_details": details,
    }


@torch.no_grad()
def save_debug_predictions_dual(
    model: DualEncoderFPN,
    dataset: Dataset,
    device: torch.device,
    amp_dtype: torch.dtype,
    save_dir: Path,
    thresholds=(0.5, 0.5, 0.5),
    n: int = 8,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    idxs = np.linspace(0, len(dataset) - 1, num=min(n, len(dataset)), dtype=int)
    colors = {
        0: np.array([255, 0, 0], dtype=np.uint8),
        1: np.array([0, 255, 0], dtype=np.uint8),
        2: np.array([0, 0, 255], dtype=np.uint8),
    }

    for idx in idxs:
        sample = dataset[idx]
        lidar = sample["lidar_values"].unsqueeze(0).to(device)
        chm = sample["chm_values"].unsqueeze(0).to(device)
        labels = sample["labels"].numpy()
        tile_id = sample["tile_id"]
        lidar = lidar.contiguous(memory_format=torch.channels_last)
        chm = chm.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, _ = model(lidar, chm)
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)

        probs = torch.sigmoid(logits)[0].cpu().numpy()
        pred = np.stack([(probs[c] >= thresholds[c]).astype(np.uint8) for c in range(3)], axis=0)

        base = sample["lidar_values"].numpy()
        base = np.transpose(base, (1, 2, 0))
        base = base - base.min()
        base = base / max(base.max(), 1e-6)
        base = (base * 255).astype(np.uint8)
        gt_overlay = base.copy()
        pred_overlay = base.copy()

        for class_idx in range(3):
            gt_mask = labels[class_idx] > 0.5
            pr_mask = pred[class_idx] > 0
            gt_overlay[gt_mask] = (0.6 * gt_overlay[gt_mask] + 0.4 * colors[class_idx]).astype(np.uint8)
            pred_overlay[pr_mask] = (0.6 * pred_overlay[pr_mask] + 0.4 * colors[class_idx]).astype(np.uint8)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(base)
        axes[0].set_title(f"Tile {tile_id} | LiDAR")
        axes[1].imshow(gt_overlay)
        axes[1].set_title("Ground truth")
        axes[2].imshow(pred_overlay)
        axes[2].set_title("Prediction")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_dir / f"tile_{tile_id}_debug.png", dpi=180)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rgb-encoder", type=str, default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--chm-encoder", type=str, default="mobilenetv3_small_100.lamb_in1k")
    parser.add_argument("--decoder-dim", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--loss-type", type=str, default="bce_dice")
    parser.add_argument("--tversky-alpha", type=float, default=0.3)
    parser.add_argument("--tversky-beta", type=float, default=0.7)
    parser.add_argument("--tversky-gamma", type=float, default=0.75)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--crop-size", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--force-recompute-stats", action="store_true")
    parser.add_argument("--concise-logs", action="store_true")
    args = parser.parse_args()

    configure_external_progress(args.concise_logs)
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_log_path = args.out_dir / "train.log"
    jsonl_log_path = args.out_dir / "train_metrics.jsonl"
    if text_log_path.exists():
        text_log_path.unlink()
    if jsonl_log_path.exists():
        jsonl_log_path.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_grad_scaler = amp_dtype == torch.float16 and device.type == "cuda"

    log_message(text_log_path, f"device={device}")
    log_message(text_log_path, f"amp_dtype={amp_dtype}")
    if device.type == "cuda":
        log_message(
            text_log_path,
            (
                f"gpu_name={torch.cuda.get_device_name(device)} "
                f"capability={torch.cuda.get_device_capability(device)} "
                f"bf16_supported={torch.cuda.is_bf16_supported()}"
            ),
        )

    maybe_render_kv_table(
        "Run Configuration",
        [
            ("Device", str(device)),
            ("AMP Dtype", str(amp_dtype).replace("torch.", "")),
            ("RGB Encoder", args.rgb_encoder),
            ("CHM Encoder", args.chm_encoder),
            ("Decoder Dim", str(args.decoder_dim)),
            ("Epochs", str(args.epochs)),
            ("Batch Size", str(args.batch_size)),
            ("Grad Accum", str(args.grad_accum)),
            ("Learning Rate", f"{args.lr:.7f}"),
            ("Encoder LR Scale", f"{args.encoder_lr_scale:.3f}"),
            ("Weight Decay", f"{args.weight_decay:.5f}"),
            ("Crop Size", str(args.crop_size)),
            ("Dropout", f"{args.dropout:.3f}"),
            ("Patience", str(args.patience)),
            ("Workers", str(args.num_workers)),
            ("Prefetch Factor", str(args.prefetch_factor)),
            ("Persistent Workers", str(args.persistent_workers)),
            ("Pretrained Encoders", str(not args.no_pretrained)),
            ("Force Recompute Stats", str(args.force_recompute_stats)),
            ("Concise Logs", str(args.concise_logs)),
        ],
        concise=args.concise_logs,
    )

    rows = build_index(args.data_root)
    log_message(text_log_path, f"found_records={len(rows)}")
    train_rows, val_rows, test_rows = make_splits(rows, val_frac=0.1, seed=args.seed)
    log_message(text_log_path, f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    (args.out_dir / "splits.json").write_text(
        json.dumps(
            {
                "train_ids": [row["tile_id"] for row in train_rows],
                "val_ids": [row["tile_id"] for row in val_rows],
                "test_ids": [row["tile_id"] for row in test_rows],
            },
            indent=2,
        )
    )

    stats = compute_stats(
        train_rows,
        args.out_dir / "stats.json",
        force_recompute=args.force_recompute_stats,
        show_progress=not args.concise_logs,
    )
    sample_weights = compute_sample_weights(train_rows, show_progress=not args.concise_logs)
    sampler_payload = {
        "sample_weight_min": float(np.min(sample_weights)),
        "sample_weight_max": float(np.max(sample_weights)),
        "sample_weight_mean": float(np.mean(sample_weights)),
    }
    (args.out_dir / "sampler_stats.json").write_text(json.dumps(sampler_payload, indent=2))
    log_message(
        text_log_path,
        (
            f"stats mean={np.round(np.array(stats['mean']), 5).tolist()} "
            f"std={np.round(np.array(stats['std']), 5).tolist()} "
            f"chm_clip=({stats['chm_p1']:.5f}, {stats['chm_p99']:.5f})"
        ),
    )
    log_message(
        text_log_path,
        (
            f"class_balance positive_fraction={np.round(np.array(stats['positive_fraction']), 6).tolist()} "
            f"pos_weight={np.round(np.array(stats['pos_weight']), 3).tolist()} "
            f"sampler={json.dumps(sampler_payload)}"
        ),
    )

    train_ds = ChactunDualEncoderDataset(train_rows, stats, train=True, crop_size=args.crop_size)
    val_ds = ChactunDualEncoderDataset(val_rows, stats, train=False, crop_size=args.crop_size)
    test_ds = ChactunDualEncoderDataset(test_rows, stats, train=False, crop_size=args.crop_size)

    data_loader_generator = torch.Generator()
    data_loader_generator.manual_seed(args.seed)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": False,
        "worker_init_fn": seed_worker,
        "generator": data_loader_generator,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=data_loader_generator,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = DualEncoderFPN(
        rgb_encoder_name=args.rgb_encoder,
        chm_encoder_name=args.chm_encoder,
        decoder_dim=args.decoder_dim,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
    ).to(device)
    model = model.to(memory_format=torch.channels_last)

    pos_weight = torch.tensor(stats["pos_weight"], dtype=torch.float32, device=device)
    criterion = build_criterion(
        loss_type=args.loss_type,
        pos_weight=pos_weight,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        tversky_gamma=args.tversky_gamma,
    )

    encoder_params = []
    decoder_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("rgb_encoder") or name.startswith("chm_encoder"):
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.lr * args.encoder_lr_scale},
            {"params": decoder_params, "lr": args.lr},
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = math.ceil(len(train_loader) / max(args.grad_accum, 1)) * args.epochs
    warmup_steps = max(100, int(total_steps * 0.05))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=args.lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    best_epoch = 0
    best_metrics = None
    best_train_loss = None
    best_thresholds = default_thresholds()
    best_val_mean_iou = -1.0
    epochs_without_improve = 0
    global_step = 0
    train_history = []

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        sample_count = 0

        for step, batch in enumerate(tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}", disable=args.concise_logs), start=1):
            lidar = batch["lidar_values"].to(device, non_blocking=True)
            chm = batch["chm_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            lidar = lidar.contiguous(memory_format=torch.channels_last)
            chm = chm.contiguous(memory_format=torch.channels_last)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, aux_logits = model(lidar, chm)
                logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                aux_logits = F.interpolate(aux_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                loss = criterion(logits, labels) + 0.3 * criterion(aux_logits, labels)
                loss = loss / max(args.grad_accum, 1)

            scaler.scale(loss).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                if global_step > warmup_steps:
                    scheduler.step()
                else:
                    warmup_frac = global_step / max(warmup_steps, 1)
                    for group, base_lr in zip(optimizer.param_groups, [args.lr * args.encoder_lr_scale, args.lr], strict=True):
                        group["lr"] = base_lr * warmup_frac

            running_loss += loss.item() * lidar.size(0) * max(args.grad_accum, 1)
            sample_count += lidar.size(0)

            if not args.concise_logs and (step % args.log_every == 0 or step == len(train_loader)):
                mem = gpu_memory_gb(device)
                if mem:
                    log_message(
                        text_log_path,
                        (
                            f"epoch={epoch} step={step}/{len(train_loader)} "
                            f"loss={(running_loss / max(sample_count, 1)):.4f} "
                            f"lr={optimizer.param_groups[-1]['lr']:.7f} mem={json.dumps(mem)}"
                        ),
                    )

        train_loss = running_loss / max(sample_count, 1)
        val_metrics = evaluate_dual_encoder(
            model,
            val_loader,
            criterion,
            device,
            amp_dtype,
            thresholds=default_thresholds(),
            show_progress=not args.concise_logs,
        )
        epoch_seconds = time.time() - epoch_start
        current_lr = optimizer.param_groups[-1]["lr"]
        maybe_render_epoch_summary(
            epoch,
            args.epochs,
            train_loss,
            val_metrics,
            epoch_seconds,
            current_lr,
            concise=args.concise_logs,
        )
        log_message(
            text_log_path,
            (
                f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_mean_iou={val_metrics['mean_iou']:.4f} "
                f"building={val_metrics['building_iou']:.4f} "
                f"platform={val_metrics['platform_iou']:.4f} "
                f"aguada={val_metrics['aguada_iou']:.4f} epoch_seconds={epoch_seconds:.1f}"
            ),
        )

        metrics_row = {
            "timestamp": now_ts(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "building_iou": val_metrics["building_iou"],
            "platform_iou": val_metrics["platform_iou"],
            "aguada_iou": val_metrics["aguada_iou"],
            "mean_iou": val_metrics["mean_iou"],
            "lr": current_lr,
            "epoch_seconds": epoch_seconds,
        }
        append_jsonl(jsonl_log_path, metrics_row)
        train_history.append(metrics_row)

        improved = val_metrics["mean_iou"] > best_val_mean_iou
        if improved:
            best_val_mean_iou = val_metrics["mean_iou"]
            best_epoch = epoch
            best_metrics = val_metrics
            best_train_loss = train_loss
            epochs_without_improve = 0
            torch.save(model.state_dict(), args.out_dir / "best_model.pt")
            (args.out_dir / "best_val_metrics.json").write_text(json.dumps(best_metrics, indent=2))
        else:
            epochs_without_improve += 1

        if epochs_without_improve >= args.patience:
            log_message(text_log_path, f"early_stop patience={args.patience} reached at epoch={epoch}")
            break

    if best_metrics is None:
        raise RuntimeError("Training did not produce any validation metrics.")

    maybe_render_best_checkpoint_summary(best_epoch, best_metrics, best_train_loss, concise=args.concise_logs)

    state_dict = torch.load(args.out_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.to(memory_format=torch.channels_last)

    thresholds_payload = tune_thresholds_dual_encoder(
        model,
        val_loader,
        device,
        amp_dtype,
        show_progress=not args.concise_logs,
    )
    best_thresholds = (
        thresholds_payload["building"],
        thresholds_payload["platform"],
        thresholds_payload["aguada"],
    )
    thresholds_out = {
        "rgb_encoder": args.rgb_encoder,
        "chm_encoder": args.chm_encoder,
        "building": best_thresholds[0],
        "platform": best_thresholds[1],
        "aguada": best_thresholds[2],
        "search_details": thresholds_payload["search_details"],
    }
    (args.out_dir / "thresholds.json").write_text(json.dumps(thresholds_out, indent=2))

    val_metrics_tuned = evaluate_dual_encoder(
        model,
        val_loader,
        criterion,
        device,
        amp_dtype,
        thresholds=best_thresholds,
        show_progress=not args.concise_logs,
    )
    test_metrics = evaluate_dual_encoder(
        model,
        test_loader,
        criterion,
        device,
        amp_dtype,
        thresholds=default_thresholds(),
        show_progress=not args.concise_logs,
    )
    test_metrics_tuned = evaluate_dual_encoder(
        model,
        test_loader,
        criterion,
        device,
        amp_dtype,
        thresholds=best_thresholds,
        show_progress=not args.concise_logs,
    )

    (args.out_dir / "val_metrics_tuned.json").write_text(
        json.dumps({"thresholds": list(best_thresholds), "val_metrics": val_metrics_tuned}, indent=2)
    )
    (args.out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    (args.out_dir / "test_metrics_tuned.json").write_text(
        json.dumps({"thresholds": list(best_thresholds), "test_metrics": test_metrics_tuned}, indent=2)
    )
    (args.out_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_train_loss": best_train_loss,
                "best_val_metrics": best_metrics,
                "val_metrics_tuned": val_metrics_tuned,
                "test_metrics": test_metrics,
                "test_metrics_tuned": test_metrics_tuned,
            },
            indent=2,
            default=json_default,
        )
    )

    save_debug_predictions_dual(
        model,
        val_ds,
        device,
        amp_dtype,
        args.out_dir / "debug_predictions",
        thresholds=best_thresholds,
        n=6,
    )

    log_message(
        text_log_path,
        (
            f"best_epoch={best_epoch} best_val_mean_iou={best_metrics['mean_iou']:.4f} "
            f"val_mean_iou_tuned={val_metrics_tuned['mean_iou']:.4f} "
            f"test_mean_iou={test_metrics['mean_iou']:.4f} "
            f"test_mean_iou_tuned={test_metrics_tuned['mean_iou']:.4f}"
        ),
    )


if __name__ == "__main__":
    import math

    main()
