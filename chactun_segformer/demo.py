import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F

from scripts.train_segformer_chactun import (
    CLASS_NAMES,
    ChactunDataset,
    build_index,
    build_model,
    load_model_state,
    make_splits,
    read_chm,
    read_lidar,
    read_mask_stack,
)


CLASS_COLORS = {
    "building": np.array([255, 80, 80], dtype=np.uint8),
    "platform": np.array([80, 230, 120], dtype=np.uint8),
    "aguada": np.array([80, 140, 255], dtype=np.uint8),
}


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_run_dir() -> Path:
    return default_repo_root() / "outputs" / "upernet_convnext_small_lidar_chm"


def default_data_root() -> Path:
    return Path("/root/chactun")


def resolve_run_dir(run_dir: Path) -> Path:
    run_dir = Path(run_dir).expanduser()
    candidates = [run_dir]
    repo_outputs = default_repo_root() / "outputs"
    if run_dir.name:
        candidates.append(repo_outputs / run_dir.name)

    for candidate in candidates:
        if (candidate / "best_model.pt").exists():
            return candidate

    checked = "\n".join(f"- {candidate / 'best_model.pt'}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find `best_model.pt` for the requested run.\n"
        f"Checked:\n{checked}\n"
        "Pass `--run-dir` pointing at a finished run directory, or use one of the bundle run names under "
        f"`{repo_outputs}`."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--run-dir", type=Path, default=default_run_dir())
    parser.add_argument("--server-name", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--inbrowser", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def ensure_uint8_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)
    return image


def lidar_to_display(lidar: np.ndarray) -> np.ndarray:
    lidar = lidar.astype(np.float32)
    lidar = lidar - lidar.min()
    lidar = lidar / max(float(lidar.max()), 1e-6)
    return ensure_uint8_rgb(lidar)


def chm_to_display(chm: np.ndarray, chm_p1: float, chm_p99: float) -> np.ndarray:
    chm = np.clip(chm.astype(np.float32), chm_p1, chm_p99)
    chm = (chm - chm_p1) / max(chm_p99 - chm_p1, 1e-6)
    heat = cv2.applyColorMap((chm * 255.0).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def overlay_masks(base: np.ndarray, masks: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    canvas = base.astype(np.float32).copy()
    for class_index, class_name in enumerate(CLASS_NAMES):
        if class_index >= masks.shape[-1]:
            break
        mask = masks[..., class_index] > 0.5
        if not np.any(mask):
            continue
        color = CLASS_COLORS[class_name].astype(np.float32)
        canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color
    return np.clip(canvas, 0, 255).astype(np.uint8)


def overlay_single_mask(base: np.ndarray, mask: np.ndarray, class_name: str, alpha: float = 0.48) -> np.ndarray:
    canvas = base.astype(np.float32).copy()
    mask = mask.astype(bool)
    if np.any(mask):
        color = CLASS_COLORS[class_name].astype(np.float32)
        canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * color
    return np.clip(canvas, 0, 255).astype(np.uint8)


def probability_heatmap(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs.astype(np.float32), 0.0, 1.0)
    heat = cv2.applyColorMap((probs * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def iou_for_pair(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float((inter + 1e-6) / (union + 1e-6))


class DemoApp:
    def __init__(self, data_root: Path, run_dir: Path):
        self.data_root = data_root
        self.run_dir = resolve_run_dir(run_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        torch.set_float32_matmul_precision("high")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        rows = build_index(data_root)
        _, self.val_rows, _ = make_splits(rows, val_frac=0.1, seed=42)
        self.index_by_tile_id = {row["tile_id"]: idx for idx, row in enumerate(self.val_rows)}
        checkpoint = torch.load(self.run_dir / "best_model.pt", map_location="cpu")
        self.stats = checkpoint.get("stats")
        if self.stats is None:
            stats_path = self.run_dir / "stats.json"
            self.stats = json.loads(stats_path.read_text())
        self.thresholds = self._load_thresholds(checkpoint)
        self.dataset = ChactunDataset(self.val_rows, self.stats, train=False)
        self.model = build_model(checkpoint["model_type"], checkpoint["model_name"]).to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)
        load_model_state(self.model, checkpoint["model_state"])
        self.model.eval()

    def _load_thresholds(self, checkpoint: dict) -> tuple[float, float, float]:
        thresholds_path = self.run_dir / "thresholds.json"
        if thresholds_path.exists():
            payload = json.loads(thresholds_path.read_text())
            return tuple(float(payload[name]) for name in CLASS_NAMES)
        saved = checkpoint.get("thresholds")
        if saved is not None:
            return tuple(float(x) for x in saved)
        return (0.5, 0.5, 0.5)

    @property
    def tile_ids(self) -> list[int]:
        return [row["tile_id"] for row in self.val_rows]

    @lru_cache(maxsize=512)
    def predict_probs(self, index: int) -> np.ndarray:
        sample = self.dataset[index]
        x = sample["pixel_values"].unsqueeze(0).to(self.device)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=(self.device.type == "cuda"),
            ):
                logits = self.model(x)
                logits = F.interpolate(logits, size=sample["labels"].shape[-2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(logits[0]).cpu().numpy()

    def render_artifacts(self, index: int, building_thr: float, platform_thr: float, aguada_thr: float) -> dict:
        index = int(np.clip(index, 0, len(self.val_rows) - 1))
        row = self.val_rows[index]
        lidar = read_lidar(row["lidar"])
        chm = read_chm(row["chm"])[..., 0]
        gt = read_mask_stack(row["mask_paths"]).astype(np.float32)
        probs = self.predict_probs(index)
        thresholds = np.array([building_thr, platform_thr, aguada_thr], dtype=np.float32)
        pred = np.transpose(probs >= thresholds[:, None, None], (1, 2, 0)).astype(np.float32)

        lidar_image = lidar_to_display(lidar)
        chm_image = chm_to_display(chm, self.stats["chm_p1"], self.stats["chm_p99"])
        gt_overlay = overlay_masks(lidar_image, gt)
        pred_overlay = overlay_masks(lidar_image, pred)

        metrics_rows = []
        gallery = []
        for class_index, class_name in enumerate(CLASS_NAMES):
            class_gt = gt[..., class_index] > 0.5
            class_pred = pred[..., class_index] > 0.5
            class_probs = probs[class_index]
            iou = iou_for_pair(class_pred, class_gt)
            metrics_rows.append(
                [
                    class_name,
                    round(float(thresholds[class_index]), 3),
                    int(class_gt.sum()),
                    int(class_pred.sum()),
                    round(float(class_probs.mean()), 4),
                    round(iou, 4),
                ]
            )
            panel = np.concatenate(
                [
                    overlay_single_mask(lidar_image, gt[..., class_index] > 0.5, class_name),
                    probability_heatmap(class_probs),
                    overlay_single_mask(lidar_image, pred[..., class_index] > 0.5, class_name),
                ],
                axis=1,
            )
            gallery.append((panel, f"{class_name} | gt | probability | prediction"))

        info_md = "\n".join(
            [
                f"**Run:** `{self.run_dir}`",
                f"**Tile:** `{row['tile_id']}`",
                f"**Val Index:** `{index + 1} / {len(self.val_rows)}`",
                f"**Thresholds:** `building={thresholds[0]:.2f}` `platform={thresholds[1]:.2f}` `aguada={thresholds[2]:.2f}`",
            ]
        )
        comparison = np.concatenate([lidar_image, gt_overlay, pred_overlay], axis=1)
        return {
            "index": index,
            "tile_id": row["tile_id"],
            "info_md": info_md,
            "lidar_image": lidar_image,
            "chm_image": chm_image,
            "gt_overlay": gt_overlay,
            "pred_overlay": pred_overlay,
            "comparison": comparison,
            "metrics_rows": metrics_rows,
            "gallery": gallery,
            "thresholds": thresholds.tolist(),
        }

    def render(self, index: int, building_thr: float, platform_thr: float, aguada_thr: float):
        artifacts = self.render_artifacts(index, building_thr, platform_thr, aguada_thr)
        return (
            gr.update(value=artifacts["tile_id"]),
            artifacts["info_md"],
            artifacts["lidar_image"],
            artifacts["chm_image"],
            artifacts["gt_overlay"],
            artifacts["pred_overlay"],
            artifacts["metrics_rows"],
            artifacts["gallery"],
        )


def build_demo(app: DemoApp) -> gr.Blocks:
    initial_thresholds = app.thresholds
    with gr.Blocks(title="Chactun Validation Demo") as demo:
        gr.Markdown(
            "# Chactun Validation Demo\n"
            "Browse validation tiles from the current best run and compare ground truth against thresholded predictions."
        )
        with gr.Row():
            tile_dropdown = gr.Dropdown(
                choices=app.tile_ids,
                value=app.tile_ids[0],
                label="Validation Tile ID",
            )
            index_slider = gr.Slider(
                minimum=0,
                maximum=len(app.val_rows) - 1,
                step=1,
                value=0,
                label="Validation Index",
            )
        with gr.Row():
            prev_button = gr.Button("Prev")
            next_button = gr.Button("Next")
            random_button = gr.Button("Random")
            reset_button = gr.Button("Reset Tuned Thresholds")
        with gr.Row():
            building_thr = gr.Slider(0.05, 0.99, value=initial_thresholds[0], step=0.01, label="Building Threshold")
            platform_thr = gr.Slider(0.05, 0.99, value=initial_thresholds[1], step=0.01, label="Platform Threshold")
            aguada_thr = gr.Slider(0.05, 0.99, value=initial_thresholds[2], step=0.01, label="Aguada Threshold")
        info_md = gr.Markdown()
        with gr.Row():
            lidar_image = gr.Image(label="LiDAR RGB", type="numpy")
            chm_image = gr.Image(label="CHM Heatmap", type="numpy")
        with gr.Row():
            gt_overlay = gr.Image(label="Ground Truth Overlay", type="numpy")
            pred_overlay = gr.Image(label="Prediction Overlay", type="numpy")
        metrics_table = gr.Dataframe(
            headers=["class", "threshold", "gt_pixels", "pred_pixels", "mean_prob", "iou"],
            datatype=["str", "number", "number", "number", "number", "number"],
            interactive=False,
            wrap=True,
            label="Per-Class Metrics For This Tile",
        )
        class_gallery = gr.Gallery(label="Per-Class Views", columns=1, object_fit="contain", height="auto")

        def render_from_index(index, b, p, a):
            return app.render(int(index), float(b), float(p), float(a))

        def render_from_tile(tile_id, b, p, a):
            index = app.index_by_tile_id[int(tile_id)]
            return [gr.update(value=index), *app.render(index, float(b), float(p), float(a))]

        def shift_index(index, delta):
            next_index = int(np.clip(int(index) + delta, 0, len(app.val_rows) - 1))
            return next_index

        def random_index():
            return random.randint(0, len(app.val_rows) - 1)

        def reset_thresholds():
            return [*app.thresholds]

        render_outputs = [
            tile_dropdown,
            info_md,
            lidar_image,
            chm_image,
            gt_overlay,
            pred_overlay,
            metrics_table,
            class_gallery,
        ]

        demo.load(
            render_from_index,
            inputs=[index_slider, building_thr, platform_thr, aguada_thr],
            outputs=render_outputs,
        )
        index_slider.change(
            render_from_index,
            inputs=[index_slider, building_thr, platform_thr, aguada_thr],
            outputs=render_outputs,
        )
        tile_dropdown.change(
            render_from_tile,
            inputs=[tile_dropdown, building_thr, platform_thr, aguada_thr],
            outputs=[index_slider, *render_outputs],
        )
        for threshold_slider in (building_thr, platform_thr, aguada_thr):
            threshold_slider.release(
                render_from_index,
                inputs=[index_slider, building_thr, platform_thr, aguada_thr],
                outputs=render_outputs,
            )
        prev_button.click(lambda index: shift_index(index, -1), inputs=[index_slider], outputs=[index_slider]).then(
            render_from_index,
            inputs=[index_slider, building_thr, platform_thr, aguada_thr],
            outputs=render_outputs,
        )
        next_button.click(lambda index: shift_index(index, 1), inputs=[index_slider], outputs=[index_slider]).then(
            render_from_index,
            inputs=[index_slider, building_thr, platform_thr, aguada_thr],
            outputs=render_outputs,
        )
        random_button.click(random_index, outputs=[index_slider]).then(
            render_from_index,
            inputs=[index_slider, building_thr, platform_thr, aguada_thr],
            outputs=render_outputs,
        )
        reset_button.click(reset_thresholds, outputs=[building_thr, platform_thr, aguada_thr]).then(
            render_from_index,
            inputs=[index_slider, building_thr, platform_thr, aguada_thr],
            outputs=render_outputs,
        )
    return demo


def main() -> None:
    args = parse_args()
    app = DemoApp(data_root=args.data_root, run_dir=args.run_dir)
    if args.smoke_test:
        tile_update, info_md, *_rest = app.render(0, *app.thresholds)
        tile_id = tile_update["value"]
        print(json.dumps({"tile_id": tile_id, "info": info_md}, indent=2))
        return
    demo = build_demo(app)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        inbrowser=args.inbrowser,
    )


if __name__ == "__main__":
    main()
