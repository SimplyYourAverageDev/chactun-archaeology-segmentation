import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile


CLASS_NAMES = ("building", "platform", "aguada")
CHM_DIR_NAMES = ("CHM", "chm")


def read_lidar(path: Path) -> np.ndarray:
    x = tifffile.imread(path)
    if x.ndim == 3 and x.shape[0] == 3 and x.shape[-1] != 3:
        x = np.moveaxis(x, 0, -1)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"Expected LiDAR HxWx3, got {x.shape} at {path}")
    return x.astype(np.float32)


def read_chm(path: Path) -> np.ndarray:
    x = tifffile.imread(path)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2:
        raise ValueError(f"Expected CHM HxW, got {x.shape} at {path}")
    return x.astype(np.float32)


def decode_mask_binary(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(np.float32)
    if mask.max() <= 1.0:
        return (mask > 0.5).astype(np.float32)
    fg_if_black = (mask < 128).astype(np.float32)
    fg_if_white = (mask > 127).astype(np.float32)
    return fg_if_black if fg_if_black.mean() < fg_if_white.mean() else fg_if_white


def read_mask(path: Path) -> np.ndarray:
    x = tifffile.imread(path)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2:
        raise ValueError(f"Expected mask HxW, got {x.shape} at {path}")
    return decode_mask_binary(x)


def find_chm_path(data_root: Path, tile_id: int) -> Path:
    candidates = []
    for dir_name in CHM_DIR_NAMES:
        for suffix in ("CHM", "chm"):
            candidates.append(data_root / dir_name / f"tile_{tile_id}_{suffix}.tif")
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find CHM TIFF for tile {tile_id} under {data_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tile-id", type=int, default=0)
    args = parser.parse_args()

    tile_id = args.tile_id
    lidar_path = args.data_root / "lidar" / f"tile_{tile_id}_lidar.tif"
    chm_path = find_chm_path(args.data_root, tile_id)
    mask_paths = {
        name: args.data_root / "masks" / f"tile_{tile_id}_mask_{name}.tif"
        for name in CLASS_NAMES
    }

    lidar = read_lidar(lidar_path)
    chm = read_chm(chm_path)
    masks = {name: read_mask(path) for name, path in mask_paths.items()}

    print("lidar:", lidar.shape, lidar.dtype, float(lidar.min()), float(lidar.max()))
    print("chm:", chm.shape, chm.dtype, float(chm.min()), float(chm.max()))
    for name in CLASS_NAMES:
        arr = masks[name]
        print(
            f"{name}:",
            arr.shape,
            arr.dtype,
            "foreground_ratio=",
            float(arr.mean()),
            "unique=",
            np.unique(arr).tolist(),
        )

    overlap = int((masks["building"] * masks["platform"]).sum())
    print("building_platform_overlap_pixels:", overlap)

    lidar_vis = lidar[..., :3]
    lidar_vis = lidar_vis - lidar_vis.min()
    lidar_vis = lidar_vis / max(lidar_vis.max(), 1e-6)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(lidar_vis)
    axes[0].set_title("LiDAR")
    axes[1].imshow(chm, cmap="viridis")
    axes[1].set_title("CHM")
    axes[2].imshow(masks["building"], cmap="gray")
    axes[2].set_title("Building")
    axes[3].imshow(masks["platform"], cmap="gray")
    axes[3].set_title("Platform")
    axes[4].imshow(masks["aguada"], cmap="gray")
    axes[4].set_title("Aguada")
    for ax in axes:
        ax.axis("off")

    out_path = args.data_root / "outputs" / f"inspect_tile_{tile_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
