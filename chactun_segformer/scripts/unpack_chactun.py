import argparse
import shutil
import zipfile
from pathlib import Path


ZIP_NAMES = {
    "lidar": "Chactun_ML_ready_lidar.zip",
    "chm": "Chactun_ML_ready_CHM.zip",
    "masks": "Chactun_ML_ready_masks.zip",
}


def unzip_into(zip_path: Path, out_root: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing ZIP: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-root", type=Path, default=Path("/root"))
    parser.add_argument("--out-root", type=Path, default=Path("/root/chactun"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.force and args.out_root.exists():
        shutil.rmtree(args.out_root)

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "outputs").mkdir(exist_ok=True)

    for name in ZIP_NAMES.values():
        unzip_into(args.zip_root / name, args.out_root)

    expected = [
        args.out_root / "lidar",
        args.out_root / "CHM",
        args.out_root / "masks",
    ]
    missing = [str(path) for path in expected if not path.exists()]
    if missing:
        raise RuntimeError(f"Extraction finished but expected directories are missing: {missing}")

    print(f"Extracted dataset into {args.out_root}")


if __name__ == "__main__":
    main()

