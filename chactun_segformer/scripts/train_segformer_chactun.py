import argparse
from contextlib import nullcontext
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.utils import disable_progress_bars
from rich.console import Console
from rich.table import Table
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    SegformerConfig,
    SegformerForSemanticSegmentation,
    UperNetConfig,
    UperNetForSemanticSegmentation,
    get_cosine_schedule_with_warmup,
)


CLASS_NAMES = ("building", "platform", "aguada")
CHM_DIR_NAMES = ("CHM", "chm")
MODEL_TYPES = ("segformer", "upernet")
LOSS_TYPES = ("bce_dice", "bce_tversky", "bce_focal_tversky")
STATS_VERSION = 2
console = Console()


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def strip_compiled_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix("_orig_mod."): value
        for key, value in state_dict.items()
    }


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def load_model_state(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    unwrap_model(model).load_state_dict(strip_compiled_prefix(state_dict))


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(payload, default=json_default) + "\n")


def gpu_memory_gb(device: torch.device) -> dict[str, float] | None:
    if device.type != "cuda":
        return None
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(device) / (1024**3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved(device) / (1024**3), 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3),
    }


def log_message(log_path: Path, message: str) -> None:
    line = f"[{now_ts()}] {message}"
    console.print(line)
    with log_path.open("a") as f:
        f.write(line + "\n")


def configure_external_progress(concise: bool) -> None:
    if concise:
        disable_progress_bars()


def render_kv_table(title: str, rows: list[tuple[str, str]]) -> None:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Key", style="bold")
    table.add_column("Value")
    for key, value in rows:
        table.add_row(key, value)
    console.print(table)


def render_epoch_summary(epoch: int, epochs: int, train_loss: float, val_metrics: dict, epoch_seconds: float, lr: float) -> None:
    table = Table(title=f"Epoch {epoch}/{epochs} Summary", header_style="bold green")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Train Loss", f"{train_loss:.4f}")
    table.add_row("Val Loss", f"{val_metrics['loss']:.4f}")
    table.add_row("Building IoU", f"{val_metrics['building_iou']:.4f}")
    table.add_row("Platform IoU", f"{val_metrics['platform_iou']:.4f}")
    table.add_row("Aguada IoU", f"{val_metrics['aguada_iou']:.4f}")
    table.add_row("Mean IoU", f"{val_metrics['mean_iou']:.4f}")
    table.add_row("Epoch Time", f"{epoch_seconds:.1f}s")
    table.add_row("LR End", f"{lr:.7f}")
    console.print(table)


def render_best_checkpoint_summary(best_epoch: int, best_metrics: dict, best_train_loss: float | None = None) -> None:
    table = Table(title="Best Validation Checkpoint", header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Best Epoch", str(best_epoch))
    if best_train_loss is not None:
        table.add_row("Train Loss", f"{best_train_loss:.4f}")
    table.add_row("Val Loss", f"{best_metrics['loss']:.4f}")
    table.add_row("Building IoU", f"{best_metrics['building_iou']:.4f}")
    table.add_row("Platform IoU", f"{best_metrics['platform_iou']:.4f}")
    table.add_row("Aguada IoU", f"{best_metrics['aguada_iou']:.4f}")
    table.add_row("Mean IoU", f"{best_metrics['mean_iou']:.4f}")
    console.print(table)


def maybe_render_kv_table(title: str, rows: list[tuple[str, str]], concise: bool) -> None:
    if concise:
        return
    render_kv_table(title, rows)


def maybe_render_epoch_summary(
    epoch: int,
    epochs: int,
    train_loss: float,
    val_metrics: dict,
    epoch_seconds: float,
    lr: float,
    concise: bool,
) -> None:
    if concise:
        return
    render_epoch_summary(epoch, epochs, train_loss, val_metrics, epoch_seconds, lr)


def maybe_render_best_checkpoint_summary(
    best_epoch: int,
    best_metrics: dict,
    best_train_loss: float | None,
    concise: bool,
) -> None:
    if concise:
        return
    render_best_checkpoint_summary(best_epoch, best_metrics, best_train_loss)


def label_maps() -> tuple[dict[int, str], dict[str, int]]:
    id2label = {0: "building", 1: "platform", 2: "aguada"}
    label2id = {value: key for key, value in id2label.items()}
    return id2label, label2id


def decode_mask_binary(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(np.float32)
    if mask.max() <= 1.0:
        return (mask > 0.5).astype(np.float32)
    fg_if_black = (mask < 128).astype(np.float32)
    fg_if_white = (mask > 127).astype(np.float32)
    return fg_if_black if fg_if_black.mean() < fg_if_white.mean() else fg_if_white


def sanitize_chm_array(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    valid = np.isfinite(x) & (x > -1e20) & (x < 1e20)
    if not np.any(valid):
        return np.zeros_like(x, dtype=np.float32)
    fill_value = float(np.median(x[valid]))
    out = x.copy()
    out[~valid] = fill_value
    return out


def read_lidar(path: Path) -> np.ndarray:
    x = tifffile.imread(path)
    if x.ndim == 3 and x.shape[0] == 3 and x.shape[-1] != 3:
        x = np.moveaxis(x, 0, -1)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"Expected LiDAR HxWx3, got {x.shape} at {path}")
    x = x.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    return x


def read_chm(path: Path, out_hw=(480, 480)) -> np.ndarray:
    x = tifffile.imread(path)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2:
        raise ValueError(f"Expected CHM HxW, got {x.shape} at {path}")
    x = sanitize_chm_array(x)
    if x.shape != out_hw:
        x = cv2.resize(x, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    return x[..., None]


def read_mask(path: Path) -> np.ndarray:
    x = tifffile.imread(path)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2:
        raise ValueError(f"Expected mask HxW, got {x.shape} at {path}")
    return decode_mask_binary(x)


def read_mask_stack(mask_paths: dict[str, Path]) -> np.ndarray:
    channels = [read_mask(mask_paths[name]) for name in CLASS_NAMES]
    return np.stack(channels, axis=-1)


def iter_chm_paths(data_root: Path):
    seen = set()
    for dir_name in CHM_DIR_NAMES:
        chm_dir = data_root / dir_name
        if not chm_dir.exists():
            continue
        for path in chm_dir.glob("tile_*_*.tif"):
            if path not in seen:
                seen.add(path)
                yield path


def build_index(data_root: Path) -> list[dict]:
    rows_by_tile = defaultdict(dict)

    for path in (data_root / "lidar").glob("tile_*_lidar.tif"):
        match = re.match(r"tile_(\d+)_lidar\.tif$", path.name)
        if match:
            rows_by_tile[int(match.group(1))]["lidar"] = path

    for path in iter_chm_paths(data_root):
        match = re.match(r"tile_(\d+)_chm\.tif$", path.name, flags=re.IGNORECASE)
        if match:
            rows_by_tile[int(match.group(1))]["chm"] = path

    for path in (data_root / "masks").glob("tile_*_mask_*.tif"):
        match = re.match(r"tile_(\d+)_mask_(building|platform|aguada)\.tif$", path.name)
        if match:
            tile_id = int(match.group(1))
            rows_by_tile[tile_id][f"mask_{match.group(2)}"] = path

    rows = []
    for tile_id, parts in sorted(rows_by_tile.items()):
        required = {"lidar", "chm", "mask_building", "mask_platform", "mask_aguada"}
        if required.issubset(parts):
            rows.append(
                {
                    "tile_id": tile_id,
                    "lidar": parts["lidar"],
                    "chm": parts["chm"],
                    "mask_paths": {
                        "building": parts["mask_building"],
                        "platform": parts["mask_platform"],
                        "aguada": parts["mask_aguada"],
                    },
                }
            )

    if not rows:
        raise RuntimeError(f"No complete records found under {data_root}")
    return rows


def make_splits(rows: list[dict], val_frac: float = 0.1, seed: int = 42):
    public = [row for row in rows if row["tile_id"] <= 1764]
    private = [row for row in rows if row["tile_id"] >= 1765]

    if len(public) >= 1000 and len(private) >= 100:
        public_ids = [row["tile_id"] for row in public]
        train_ids, val_ids = train_test_split(
            public_ids,
            test_size=val_frac,
            random_state=seed,
            shuffle=True,
        )
        train_id_set = set(train_ids)
        val_id_set = set(val_ids)
        train = [row for row in public if row["tile_id"] in train_id_set]
        val = [row for row in public if row["tile_id"] in val_id_set]
        test = private
        return train, val, test

    all_ids = [row["tile_id"] for row in rows]
    train_ids, temp_ids = train_test_split(
        all_ids,
        test_size=0.2,
        random_state=seed,
        shuffle=True,
    )
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.5,
        random_state=seed,
        shuffle=True,
    )
    train_id_set = set(train_ids)
    val_id_set = set(val_ids)
    test_id_set = set(test_ids)
    train = [row for row in rows if row["tile_id"] in train_id_set]
    val = [row for row in rows if row["tile_id"] in val_id_set]
    test = [row for row in rows if row["tile_id"] in test_id_set]
    return train, val, test


def validate_cached_stats(stats: dict) -> str | None:
    required = {
        "stats_version",
        "chm_p1",
        "chm_p99",
        "mean",
        "std",
        "pos_weight",
        "positive_fraction",
    }
    missing = sorted(required - set(stats))
    if missing:
        return f"missing_keys={missing}"
    if stats["stats_version"] != STATS_VERSION:
        return f"stats_version={stats['stats_version']} expected={STATS_VERSION}"
    if len(stats["mean"]) != 4 or len(stats["std"]) != 4:
        return "expected_4_input_channels"
    if len(stats["pos_weight"]) != 3 or len(stats["positive_fraction"]) != 3:
        return "expected_3_target_channels"

    numeric_values = [
        stats["chm_p1"],
        stats["chm_p99"],
        *stats["mean"],
        *stats["std"],
        *stats["pos_weight"],
        *stats["positive_fraction"],
    ]
    if not all(np.isfinite(numeric_values)):
        return "non_finite_values"
    if stats["chm_p1"] >= stats["chm_p99"]:
        return "invalid_chm_percentile_order"
    chm_span = stats["chm_p99"] - stats["chm_p1"]
    if max(abs(stats["chm_p1"]), abs(stats["chm_p99"]), abs(chm_span)) > 1e6:
        return "implausible_chm_range"
    return None


def compute_stats(
    train_rows: list[dict],
    out_json: Path,
    force_recompute: bool = False,
    show_progress: bool = True,
) -> dict:
    if out_json.exists() and not force_recompute:
        stats = json.loads(out_json.read_text())
        cache_issue = validate_cached_stats(stats)
        if cache_issue is None:
            return stats
        console.print(
            f"[yellow]Ignoring cached stats at {out_json} ({cache_issue}) and recomputing.[/yellow]"
        )

    rng = np.random.default_rng(42)
    chm_samples = []

    for row in tqdm(train_rows, desc="Sampling CHM", disable=not show_progress):
        chm = sanitize_chm_array(tifffile.imread(row["chm"])).reshape(-1)
        sample_size = min(2000, chm.size)
        idx = rng.choice(chm.size, size=sample_size, replace=False)
        chm_samples.append(chm[idx])

    chm_samples = np.concatenate(chm_samples)
    chm_p1 = float(np.percentile(chm_samples, 1))
    chm_p99 = float(np.percentile(chm_samples, 99))

    channel_sum = np.zeros(4, dtype=np.float64)
    channel_sq = np.zeros(4, dtype=np.float64)
    pixel_count = 0
    pos_pixels = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for row in tqdm(train_rows, desc="Computing stats", disable=not show_progress):
        lidar = read_lidar(row["lidar"])
        chm = read_chm(row["chm"])
        chm = np.clip(chm, chm_p1, chm_p99)
        chm = (chm - chm_p1) / max(chm_p99 - chm_p1, 1e-6)
        x = np.concatenate([lidar, chm], axis=-1)
        flat = x.reshape(-1, 4)
        channel_sum += flat.sum(axis=0)
        channel_sq += np.square(flat).sum(axis=0)
        pixel_count += flat.shape[0]

        mask = read_mask_stack(row["mask_paths"])
        pos_pixels += mask.reshape(-1, 3).sum(axis=0)
        total_pixels += mask.shape[0] * mask.shape[1]

    mean = channel_sum / pixel_count
    std = np.sqrt(np.maximum(channel_sq / pixel_count - np.square(mean), 1e-8))
    neg_pixels = total_pixels - pos_pixels
    pos_weight = np.clip(neg_pixels / np.maximum(pos_pixels, 1.0), 1.0, 50.0)

    stats = {
        "stats_version": STATS_VERSION,
        "chm_p1": chm_p1,
        "chm_p99": chm_p99,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "pos_weight": pos_weight.tolist(),
        "positive_fraction": (pos_pixels / max(total_pixels, 1)).tolist(),
    }
    out_json.write_text(json.dumps(stats, indent=2))
    return stats


class ChactunDataset(Dataset):
    def __init__(self, rows: list[dict], stats: dict, train: bool):
        self.rows = rows
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        self.chm_p1 = float(stats["chm_p1"])
        self.chm_p99 = float(stats["chm_p99"])
        self.aug = (
            A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                ]
            )
            if train
            else None
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        lidar = read_lidar(row["lidar"])
        chm = read_chm(row["chm"])
        mask = read_mask_stack(row["mask_paths"])

        chm = np.clip(chm, self.chm_p1, self.chm_p99)
        chm = (chm - self.chm_p1) / max(self.chm_p99 - self.chm_p1, 1e-6)
        image = np.concatenate([lidar, chm], axis=-1)

        if self.aug is not None:
            transformed = self.aug(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        image = (image - self.mean) / np.maximum(self.std, 1e-6)
        image = np.transpose(image, (2, 0, 1)).astype(np.float32)
        mask = np.transpose(mask, (2, 0, 1)).astype(np.float32)

        return {
            "pixel_values": torch.from_numpy(image),
            "labels": torch.from_numpy(mask),
            "tile_id": row["tile_id"],
        }


class SegFormerMultiLabel(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        ref = SegformerForSemanticSegmentation.from_pretrained(model_name)
        config = SegformerConfig.from_pretrained(model_name)
        config.num_channels = 4
        config.num_labels = 3
        config.id2label, config.label2id = label_maps()
        self.model = SegformerForSemanticSegmentation(config)

        state = ref.state_dict()
        to_drop = [
            key
            for key in list(state.keys())
            if key.startswith("decode_head.classifier.")
            or key == "segformer.encoder.patch_embeddings.0.proj.weight"
        ]
        for key in to_drop:
            del state[key]
        self.model.load_state_dict(state, strict=False)

        with torch.no_grad():
            old_proj = ref.segformer.encoder.patch_embeddings[0].proj
            new_proj = self.model.segformer.encoder.patch_embeddings[0].proj
            new_proj.weight.zero_()
            new_proj.weight[:, :3] = old_proj.weight
            new_proj.weight[:, 3] = old_proj.weight.mean(dim=1)
            if old_proj.bias is not None and new_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).logits


class UperNetMultiLabel(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        ref = UperNetForSemanticSegmentation.from_pretrained(model_name)
        config = UperNetConfig.from_pretrained(model_name)
        config.backbone_config.num_channels = 4
        config.num_labels = 3
        config.id2label, config.label2id = label_maps()
        self.model = UperNetForSemanticSegmentation(config)

        state = ref.state_dict()
        to_drop = [
            key
            for key in list(state.keys())
            if key in {
                "backbone.embeddings.patch_embeddings.weight",
                "decode_head.classifier.weight",
                "decode_head.classifier.bias",
                "auxiliary_head.classifier.weight",
                "auxiliary_head.classifier.bias",
            }
        ]
        for key in to_drop:
            del state[key]
        self.model.load_state_dict(state, strict=False)

        with torch.no_grad():
            old_proj = ref.backbone.embeddings.patch_embeddings
            new_proj = self.model.backbone.embeddings.patch_embeddings
            new_proj.weight.zero_()
            new_proj.weight[:, :3] = old_proj.weight
            new_proj.weight[:, 3] = old_proj.weight.mean(dim=1)
            if old_proj.bias is not None and new_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).logits


def build_model(model_type: str, model_name: str) -> nn.Module:
    if model_type == "segformer":
        return SegFormerMultiLabel(model_name)
    if model_type == "upernet":
        return UperNetMultiLabel(model_name)
    raise ValueError(f"Unsupported model_type={model_type!r}. Expected one of {MODEL_TYPES}.")


# Backwards-compatible alias for older imports and notes.
SegFormerB2MultiLabel = SegFormerMultiLabel


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = 2.0 * (probs * targets).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))
    dice = (inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def tversky_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    tp = (probs * targets).sum(dim=(0, 2, 3))
    fp = (probs * (1.0 - targets)).sum(dim=(0, 2, 3))
    fn = ((1.0 - probs) * targets).sum(dim=(0, 2, 3))
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    loss = 1.0 - tversky
    if gamma != 1.0:
        loss = loss.pow(gamma)
    return loss.mean()


class BCEOverlapLoss(nn.Module):
    def __init__(
        self,
        pos_weight: torch.Tensor,
        mode: str = "dice",
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        tversky_gamma: float = 0.75,
    ):
        super().__init__()
        # BCEWithLogitsLoss expects pos_weight to be broadcastable to NCHW logits.
        # A flat [C] tensor can mis-broadcast against the trailing spatial dimension,
        # so store it as [C, 1, 1] for semantic segmentation.
        if pos_weight.ndim == 1:
            pos_weight = pos_weight.view(-1, 1, 1)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.mode = mode
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.tversky_gamma = tversky_gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(f"logits/targets shape mismatch: {tuple(logits.shape)} vs {tuple(targets.shape)}")
        overlap_loss = dice_loss_from_logits(logits, targets)
        if self.mode in {"tversky", "focal_tversky"}:
            gamma = self.tversky_gamma if self.mode == "focal_tversky" else 1.0
            overlap_loss = tversky_loss_from_logits(
                logits,
                targets,
                alpha=self.tversky_alpha,
                beta=self.tversky_beta,
                gamma=gamma,
            )
        return self.bce(logits, targets) + overlap_loss


class BCEDiceLoss(BCEOverlapLoss):
    def __init__(self, pos_weight: torch.Tensor):
        super().__init__(pos_weight=pos_weight, mode="dice")


def build_criterion(
    loss_type: str,
    pos_weight: torch.Tensor,
    tversky_alpha: float,
    tversky_beta: float,
    tversky_gamma: float,
) -> nn.Module:
    mode_by_loss = {
        "bce_dice": "dice",
        "bce_tversky": "tversky",
        "bce_focal_tversky": "focal_tversky",
    }
    if loss_type not in mode_by_loss:
        raise ValueError(f"Unsupported loss_type={loss_type!r}. Expected one of {LOSS_TYPES}.")
    return BCEOverlapLoss(
        pos_weight=pos_weight,
        mode=mode_by_loss[loss_type],
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        tversky_gamma=tversky_gamma,
    )


@torch.no_grad()
def compute_iou_stats(logits: torch.Tensor, targets: torch.Tensor, thresholds=(0.5, 0.5, 0.5)):
    probs = torch.sigmoid(logits)
    thr = torch.tensor(thresholds, device=probs.device).view(1, 3, 1, 1)
    preds = (probs >= thr).float()
    inter = (preds * targets).sum(dim=(0, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(0, 2, 3))
    return inter.cpu().numpy(), union.cpu().numpy()


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
    amp_dtype,
    thresholds=(0.5, 0.5, 0.5),
    show_progress: bool = True,
):
    model.eval()
    total_loss = 0.0
    total_n = 0
    inter_sum = np.zeros(3, dtype=np.float64)
    union_sum = np.zeros(3, dtype=np.float64)

    for batch in tqdm(loader, desc="Eval", leave=False, disable=not show_progress):
        x = batch["pixel_values"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        x = x.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        total_n += x.size(0)
        inter, union = compute_iou_stats(logits, y, thresholds)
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
def save_debug_predictions(model, dataset, device, amp_dtype, save_dir: Path, thresholds=(0.5, 0.5, 0.5), n=8):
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
        x = sample["pixel_values"].unsqueeze(0).to(device)
        y = sample["labels"].numpy()
        tile_id = sample["tile_id"]
        x = x.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits)[0].cpu().numpy()
        pred = np.stack([(probs[c] >= thresholds[c]).astype(np.uint8) for c in range(3)], axis=0)

        base = sample["pixel_values"].numpy()[:3]
        base = np.transpose(base, (1, 2, 0))
        base = base - base.min()
        base = base / max(base.max(), 1e-6)
        base = (base * 255).astype(np.uint8)
        gt_overlay = base.copy()
        pred_overlay = base.copy()

        for class_idx in range(3):
            gt_mask = y[class_idx] > 0.5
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
    parser.add_argument("--model-type", type=str, choices=MODEL_TYPES, default="segformer")
    parser.add_argument("--model-name", type=str, default="nvidia/segformer-b2-finetuned-ade-512-512")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--loss-type", type=str, choices=LOSS_TYPES, default="bce_dice")
    parser.add_argument("--tversky-alpha", type=float, default=0.3)
    parser.add_argument("--tversky-beta", type=float, default=0.7)
    parser.add_argument("--tversky-gamma", type=float, default=0.75)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", type=str, default="max-autotune")
    parser.add_argument("--thresholds", type=float, nargs=3, metavar=("BUILDING", "PLATFORM", "AGUADA"))
    parser.add_argument("--thresholds-json", type=Path)
    parser.add_argument("--num-visualizations", type=int, default=6)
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
    startup_rows = [
        ("Device", str(device)),
        ("AMP Dtype", str(amp_dtype).replace("torch.", "")),
        ("Model Type", args.model_type),
        ("Model", args.model_name),
        ("Epochs", str(args.epochs)),
        ("Batch Size", str(args.batch_size)),
        ("Grad Accum", str(args.grad_accum)),
        ("Learning Rate", f"{args.lr:.7f}"),
        ("Weight Decay", f"{args.weight_decay:.5f}"),
        ("Loss Type", args.loss_type),
        ("Tversky Alpha", f"{args.tversky_alpha:.3f}"),
        ("Tversky Beta", f"{args.tversky_beta:.3f}"),
        ("Tversky Gamma", f"{args.tversky_gamma:.3f}"),
        ("Patience", str(args.patience)),
        ("Workers", str(args.num_workers)),
        ("Prefetch Factor", str(args.prefetch_factor)),
        ("Persistent Workers", str(args.persistent_workers)),
        ("Log Every", str(args.log_every)),
        ("Compile", str(args.compile)),
        ("Compile Mode", args.compile_mode),
        ("Thresholds", str(tuple(args.thresholds)) if args.thresholds else "default(0.5,0.5,0.5)"),
        ("Thresholds JSON", str(args.thresholds_json) if args.thresholds_json else "-"),
        ("Visualizations", str(args.num_visualizations)),
        ("Force Recompute Stats", str(args.force_recompute_stats)),
        ("Concise Logs", str(args.concise_logs)),
    ]
    if device.type == "cuda":
        startup_rows.extend(
            [
                ("GPU", torch.cuda.get_device_name(device)),
                ("Capability", str(torch.cuda.get_device_capability(device))),
                ("BF16", str(torch.cuda.is_bf16_supported())),
            ]
        )
    maybe_render_kv_table("Run Configuration", startup_rows, concise=args.concise_logs)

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
            f"pos_weight={np.round(np.array(stats['pos_weight']), 3).tolist()}"
        ),
    )
    maybe_render_kv_table(
        "Dataset Summary",
        [
            ("Records", str(len(rows))),
            ("Train / Val / Test", f"{len(train_rows)} / {len(val_rows)} / {len(test_rows)}"),
            ("CHM Clip", f"{stats['chm_p1']:.4f} .. {stats['chm_p99']:.4f}"),
            ("Input Mean", str(np.round(np.array(stats["mean"]), 5).tolist())),
            ("Input Std", str(np.round(np.array(stats["std"]), 5).tolist())),
            ("Pos Fraction", str(np.round(np.array(stats["positive_fraction"]), 6).tolist())),
            ("Pos Weight", str(np.round(np.array(stats["pos_weight"]), 3).tolist())),
        ],
        concise=args.concise_logs,
    )
    train_ds = ChactunDataset(train_rows, stats, train=True)
    val_ds = ChactunDataset(val_rows, stats, train=False)
    test_ds = ChactunDataset(test_rows, stats, train=False)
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
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    log_message(
        text_log_path,
        (
            f"dataloaders train_steps={len(train_loader)} val_steps={len(val_loader)} "
            f"test_steps={len(test_loader)} batch_size={args.batch_size} grad_accum={args.grad_accum} "
            f"log_every={args.log_every} prefetch_factor={args.prefetch_factor} "
            f"persistent_workers={args.persistent_workers}"
        ),
    )

    model = build_model(args.model_type, args.model_name).to(device)
    model = model.to(memory_format=torch.channels_last)
    if args.compile:
        log_message(text_log_path, f"compiling_model mode={args.compile_mode}")
        model = torch.compile(model, mode=args.compile_mode)
    pos_weight = torch.tensor(stats["pos_weight"], dtype=torch.float32, device=device)
    criterion = build_criterion(
        loss_type=args.loss_type,
        pos_weight=pos_weight,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        tversky_gamma=args.tversky_gamma,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    best_val = -1.0
    best_epoch = 0
    best_metrics = None
    best_train_loss = None
    bad_epochs = 0
    patience = args.patience
    thresholds = (0.5, 0.5, 0.5)
    if args.thresholds_json is not None:
        threshold_config = json.loads(args.thresholds_json.read_text())
        thresholds = tuple(float(threshold_config[name]) for name in CLASS_NAMES)
    elif args.thresholds is not None:
        thresholds = tuple(float(x) for x in args.thresholds)
    training_start = time.perf_counter()
    global_step = 0

    log_path = args.out_dir / "log.csv"
    log_path.write_text("epoch,train_loss,val_loss,building_iou,platform_iou,aguada_iou,mean_iou\n")
    append_jsonl(
        jsonl_log_path,
        {
            "event": "run_start",
            "timestamp": now_ts(),
            "args": vars(args),
            "device": str(device),
            "amp_dtype": str(amp_dtype),
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "test_size": len(test_rows),
            "thresholds": thresholds,
        },
    )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        running_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        progress = None
        progress_context = nullcontext()
        task_id = None
        if not args.concise_logs:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Epoch {task.fields[epoch]}/{task.fields[epochs]}"),
                BarColumn(bar_width=None),
                TaskProgressColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                TextColumn("loss={task.fields[loss]:.4f}"),
                TextColumn("lr={task.fields[lr]:.6f}"),
                console=console,
                transient=False,
            )
            progress_context = progress
        with progress_context:
            if progress is not None:
                task_id = progress.add_task(
                    "train",
                    total=len(train_loader),
                    epoch=epoch,
                    epochs=args.epochs,
                    loss=0.0,
                    lr=optimizer.param_groups[0]["lr"],
                )
            for step, batch in enumerate(train_loader, start=1):
                step_start = time.perf_counter()
                x = batch["pixel_values"].to(device, non_blocking=True)
                y = batch["labels"].to(device, non_blocking=True)
                x = x.contiguous(memory_format=torch.channels_last)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(x)
                    logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                    loss = criterion(logits, y) / args.grad_accum

                if use_grad_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if step % args.grad_accum == 0 or step == len(train_loader):
                    if use_grad_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if use_grad_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

                batch_size = x.size(0)
                running_loss += loss.item() * args.grad_accum * batch_size
                seen += batch_size
                current_lr = optimizer.param_groups[0]["lr"]
                running_train_loss = running_loss / max(seen, 1)
                if progress is not None:
                    progress.update(task_id, advance=1, loss=running_train_loss, lr=current_lr)

                if step == 1 or step % args.log_every == 0 or step == len(train_loader):
                    elapsed = time.perf_counter() - step_start
                    progress_ratio = step / max(len(train_loader), 1)
                    epoch_elapsed = time.perf_counter() - epoch_start
                    eta_seconds = (epoch_elapsed / max(progress_ratio, 1e-6)) * (1.0 - progress_ratio)
                    payload = {
                        "event": "train_step",
                        "timestamp": now_ts(),
                        "epoch": epoch,
                        "step": step,
                        "steps_in_epoch": len(train_loader),
                        "global_step": global_step,
                        "batch_size": batch_size,
                        "lr": current_lr,
                        "loss": float(loss.item() * args.grad_accum),
                        "running_train_loss": float(running_train_loss),
                        "step_seconds": round(elapsed, 3),
                        "epoch_progress": round(progress_ratio, 4),
                        "epoch_eta_seconds": round(eta_seconds, 1),
                    }
                    mem = gpu_memory_gb(device)
                    if mem is not None:
                        payload.update(mem)
                    append_jsonl(jsonl_log_path, payload)
                    mem_text = ""
                    if mem is not None:
                        mem_text = (
                            f" alloc={mem['allocated_gb']:.2f}GB"
                            f" reserve={mem['reserved_gb']:.2f}GB"
                            f" max_alloc={mem['max_allocated_gb']:.2f}GB"
                        )
                    log_message(
                        text_log_path,
                        (
                            f"train_step epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                            f"global_step={global_step} loss={loss.item() * args.grad_accum:.5f} "
                            f"running_loss={running_train_loss:.5f} lr={current_lr:.7f} "
                            f"step_time={elapsed:.2f}s epoch_eta={eta_seconds:.1f}s{mem_text}"
                        ),
                    )

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            amp_dtype,
            thresholds=thresholds,
            show_progress=not args.concise_logs,
        )
        epoch_seconds = time.perf_counter() - epoch_start
        total_seconds = time.perf_counter() - training_start
        line = (
            f"{epoch},{train_loss:.6f},{val_metrics['loss']:.6f},"
            f"{val_metrics['building_iou']:.6f},{val_metrics['platform_iou']:.6f},"
            f"{val_metrics['aguada_iou']:.6f},{val_metrics['mean_iou']:.6f}\n"
        )
        with log_path.open("a") as f:
            f.write(line)

        epoch_payload = {
            "event": "epoch_end",
            "timestamp": now_ts(),
            "epoch": epoch,
            "epochs": args.epochs,
            "train_loss": float(train_loss),
            "val_loss": float(val_metrics["loss"]),
            "building_iou": float(val_metrics["building_iou"]),
            "platform_iou": float(val_metrics["platform_iou"]),
            "aguada_iou": float(val_metrics["aguada_iou"]),
            "mean_iou": float(val_metrics["mean_iou"]),
            "epoch_seconds": round(epoch_seconds, 2),
            "elapsed_seconds": round(total_seconds, 2),
            "best_val_before_epoch": float(best_val),
            "lr_end": float(optimizer.param_groups[0]["lr"]),
        }
        mem = gpu_memory_gb(device)
        if mem is not None:
            epoch_payload.update(mem)
        append_jsonl(jsonl_log_path, epoch_payload)
        maybe_render_epoch_summary(
            epoch,
            args.epochs,
            train_loss,
            val_metrics,
            epoch_seconds,
            optimizer.param_groups[0]["lr"],
            concise=args.concise_logs,
        )
        log_message(
            text_log_path,
            (
                f"epoch_end epoch={epoch}/{args.epochs} train_loss={train_loss:.4f} "
                f"val_loss={val_metrics['loss']:.4f} building_iou={val_metrics['building_iou']:.4f} "
                f"platform_iou={val_metrics['platform_iou']:.4f} aguada_iou={val_metrics['aguada_iou']:.4f} "
                f"mean_iou={val_metrics['mean_iou']:.4f} epoch_time={epoch_seconds:.1f}s "
                f"elapsed={total_seconds/60.0:.1f}m lr_end={optimizer.param_groups[0]['lr']:.7f}"
            )
        )

        if val_metrics["mean_iou"] > best_val:
            best_val = val_metrics["mean_iou"]
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            best_train_loss = float(train_loss)
            bad_epochs = 0
            torch.save(
                {
                    "model_state": unwrap_model(model).state_dict(),
                    "stats": stats,
                    "thresholds": thresholds,
                    "best_val_mean_iou": best_val,
                    "epoch": epoch,
                    "best_val_metrics": best_metrics,
                    "best_train_loss": best_train_loss,
                    "model_type": args.model_type,
                    "model_name": args.model_name,
                    "loss_type": args.loss_type,
                    "tversky_alpha": args.tversky_alpha,
                    "tversky_beta": args.tversky_beta,
                    "tversky_gamma": args.tversky_gamma,
                },
                args.out_dir / "best_model.pt",
            )
            append_jsonl(
                jsonl_log_path,
                {
                    "event": "best_checkpoint",
                    "timestamp": now_ts(),
                    "epoch": epoch,
                    "best_val_mean_iou": float(best_val),
                    "checkpoint": str(args.out_dir / "best_model.pt"),
                },
            )
            log_message(text_log_path, f"saved_best_checkpoint epoch={epoch} best_val_mean_iou={best_val:.4f}")
            save_debug_predictions(
                model=model,
                dataset=val_ds,
                device=device,
                amp_dtype=amp_dtype,
                save_dir=args.out_dir / "visualization",
                thresholds=thresholds,
                n=args.num_visualizations,
            )
            log_message(
                text_log_path,
                f"saved_visualizations dir={args.out_dir / 'visualization'} count={args.num_visualizations}",
            )
        else:
            bad_epochs += 1
            log_message(text_log_path, f"no_improvement epoch={epoch} bad_epochs={bad_epochs}/{patience}")
            if bad_epochs >= patience:
                append_jsonl(
                    jsonl_log_path,
                    {"event": "early_stop", "timestamp": now_ts(), "epoch": epoch, "patience": patience},
                )
                log_message(text_log_path, f"early_stopping_epoch={epoch}")
                break

    checkpoint = torch.load(args.out_dir / "best_model.pt", map_location=device)
    load_model_state(model, checkpoint["model_state"])
    thresholds = tuple(checkpoint.get("thresholds", thresholds))
    best_epoch = int(checkpoint.get("epoch", best_epoch))
    best_metrics = checkpoint.get("best_val_metrics", best_metrics)
    best_train_loss = checkpoint.get("best_train_loss", best_train_loss)
    if best_metrics is not None:
        (args.out_dir / "best_val_metrics.json").write_text(json.dumps(best_metrics, indent=2))
        maybe_render_best_checkpoint_summary(
            best_epoch,
            best_metrics,
            best_train_loss,
            concise=args.concise_logs,
        )
        log_message(
            text_log_path,
            (
                f"best_checkpoint epoch={best_epoch} "
                f"val_loss={best_metrics['loss']:.4f} "
                f"building_iou={best_metrics['building_iou']:.4f} "
                f"platform_iou={best_metrics['platform_iou']:.4f} "
                f"aguada_iou={best_metrics['aguada_iou']:.4f} "
                f"mean_iou={best_metrics['mean_iou']:.4f}"
            ),
        )
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
        amp_dtype,
        thresholds=thresholds,
        show_progress=not args.concise_logs,
    )
    (args.out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    append_jsonl(
        jsonl_log_path,
        {
            "event": "test_end",
            "timestamp": now_ts(),
            **{k: float(v) for k, v in test_metrics.items()},
        },
    )
    log_message(text_log_path, f"final_test_metrics={json.dumps(test_metrics)}")
    maybe_render_kv_table(
        "Final Test Metrics",
        [
            ("Loss", f"{test_metrics['loss']:.4f}"),
            ("Building IoU", f"{test_metrics['building_iou']:.4f}"),
            ("Platform IoU", f"{test_metrics['platform_iou']:.4f}"),
            ("Aguada IoU", f"{test_metrics['aguada_iou']:.4f}"),
            ("Mean IoU", f"{test_metrics['mean_iou']:.4f}"),
        ],
        concise=args.concise_logs,
    )
    if args.concise_logs:
        print(json.dumps(test_metrics, separators=(",", ":")))
    else:
        print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
