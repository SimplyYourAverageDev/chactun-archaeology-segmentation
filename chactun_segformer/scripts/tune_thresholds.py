import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_segformer_chactun import (
    BCEDiceLoss,
    ChactunDataset,
    build_model,
    build_index,
    evaluate,
    load_model_state,
    make_splits,
)


def collect_val_outputs(model, loader, device, amp_dtype):
    probs_all = []
    targets_all = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Collecting validation outputs"):
            x = batch["pixel_values"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x)
                logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            probs_all.append(torch.sigmoid(logits).cpu())
            targets_all.append(y.cpu())
    return torch.cat(probs_all, dim=0), torch.cat(targets_all, dim=0)


def iou_for_threshold(prob_map: torch.Tensor, target_map: torch.Tensor, threshold: float) -> float:
    pred = (prob_map >= threshold).float()
    inter = float((pred * target_map).sum().item())
    union = float(((pred + target_map) > 0).float().sum().item())
    return (inter + 1e-6) / (union + 1e-6)


def search_thresholds(probs: torch.Tensor, targets: torch.Tensor):
    thresholds = []
    per_class_iou = []
    search_details = []

    for class_idx in range(3):
        p = probs[:, class_idx]
        y = targets[:, class_idx]

        coarse_candidates = np.arange(0.10, 0.91, 0.05)
        best_thr = 0.5
        best_iou = -1.0
        for thr in coarse_candidates:
            iou = iou_for_threshold(p, y, float(thr))
            if iou > best_iou:
                best_iou = iou
                best_thr = float(thr)

        fine_low = max(0.05, best_thr - 0.08)
        fine_high = min(0.95, best_thr + 0.08)
        fine_candidates = np.arange(fine_low, fine_high + 1e-9, 0.01)
        fine_best_thr = best_thr
        fine_best_iou = best_iou
        for thr in fine_candidates:
            iou = iou_for_threshold(p, y, float(thr))
            if iou > fine_best_iou:
                fine_best_iou = iou
                fine_best_thr = float(thr)

        thresholds.append(fine_best_thr)
        per_class_iou.append(fine_best_iou)
        search_details.append(
            {
                "coarse_best_threshold": best_thr,
                "coarse_best_iou": best_iou,
                "fine_search_range": [round(float(fine_low), 4), round(float(fine_high), 4)],
                "fine_best_threshold": fine_best_thr,
                "fine_best_iou": fine_best_iou,
            }
        )
    return thresholds, per_class_iou, search_details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    rows = build_index(args.data_root)
    _, val_rows, _ = make_splits(rows, val_frac=0.1, seed=args.seed)
    checkpoint = torch.load(args.run_dir / "best_model.pt", map_location=device)
    stats = checkpoint["stats"]
    model_type = checkpoint.get("model_type", "segformer")
    model_name = checkpoint.get("model_name", "nvidia/segformer-b2-finetuned-ade-512-512")

    val_ds = ChactunDataset(val_rows, stats, train=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(model_type, model_name).to(device)
    load_model_state(model, checkpoint["model_state"])
    model = model.to(memory_format=torch.channels_last)

    probs, targets = collect_val_outputs(model, val_loader, device, amp_dtype)
    thresholds, threshold_ious, search_details = search_thresholds(probs, targets)
    (args.run_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "model_name": model_name,
                "building": thresholds[0],
                "platform": thresholds[1],
                "aguada": thresholds[2],
                "val_iou_at_best_threshold": {
                    "building": threshold_ious[0],
                    "platform": threshold_ious[1],
                    "aguada": threshold_ious[2],
                },
                "search_details": {
                    "building": search_details[0],
                    "platform": search_details[1],
                    "aguada": search_details[2],
                },
            },
            indent=2,
        )
    )

    pos_weight = torch.tensor(stats["pos_weight"], dtype=torch.float32, device=device)
    criterion = BCEDiceLoss(pos_weight=pos_weight)
    tuned_metrics = evaluate(model, val_loader, criterion, device, amp_dtype, thresholds=tuple(thresholds))
    (args.run_dir / "val_metrics_tuned.json").write_text(json.dumps(tuned_metrics, indent=2))
    print(json.dumps({"thresholds": thresholds, "val_metrics": tuned_metrics}, indent=2))


if __name__ == "__main__":
    main()
