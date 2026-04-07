import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo import DemoApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/root/chactun"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "outputs" / "upernet_convnext_small_lidar_chm",
    )
    parser.add_argument(
        "--out-zip",
        type=Path,
        default=PROJECT_ROOT.parent / "artifacts" / "chactun_best_val_comparisons.zip",
    )
    parser.add_argument("--jpeg-quality", type=int, default=90)
    return parser.parse_args()


def encode_jpeg(image_rgb, quality: int) -> bytes:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG")
    return encoded.tobytes()


def main() -> None:
    args = parse_args()
    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    app = DemoApp(data_root=args.data_root, run_dir=args.run_dir)
    thresholds = app.thresholds

    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(
        [
            "tile_id",
            "val_index",
            "building_threshold",
            "platform_threshold",
            "aguada_threshold",
            "building_iou",
            "platform_iou",
            "aguada_iou",
            "building_gt_pixels",
            "platform_gt_pixels",
            "aguada_gt_pixels",
            "building_pred_pixels",
            "platform_pred_pixels",
            "aguada_pred_pixels",
        ]
    )

    with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        readme = (
            "Chactun validation-set comparisons for the current best public run.\n"
            "Files are matched by tile id.\n"
            "ground_truth/tile_XXXX_ground_truth.jpg contains the validation overlay.\n"
            "prediction/tile_XXXX_prediction.jpg contains the model prediction overlay using tuned thresholds.\n"
            "index.csv contains per-tile IoU and pixel counts.\n"
        )
        zf.writestr("README.txt", readme)

        for index, row in enumerate(app.val_rows):
            artifacts = app.render_artifacts(index, *thresholds)
            tile_id = int(artifacts["tile_id"])
            tile_stem = f"tile_{tile_id:04d}"

            zf.writestr(
                f"ground_truth/{tile_stem}_ground_truth.jpg",
                encode_jpeg(artifacts["gt_overlay"], args.jpeg_quality),
            )
            zf.writestr(
                f"prediction/{tile_stem}_prediction.jpg",
                encode_jpeg(artifacts["pred_overlay"], args.jpeg_quality),
            )

            metrics = {row[0]: row for row in artifacts["metrics_rows"]}
            writer.writerow(
                [
                    tile_id,
                    index,
                    round(float(thresholds[0]), 4),
                    round(float(thresholds[1]), 4),
                    round(float(thresholds[2]), 4),
                    metrics["building"][5],
                    metrics["platform"][5],
                    metrics["aguada"][5],
                    metrics["building"][2],
                    metrics["platform"][2],
                    metrics["aguada"][2],
                    metrics["building"][3],
                    metrics["platform"][3],
                    metrics["aguada"][3],
                ]
            )

        zf.writestr("index.csv", csv_buffer.getvalue())

    print(args.out_zip)


if __name__ == "__main__":
    main()
