import argparse
import os
import shutil
import subprocess
from pathlib import Path
from PIL import Image
from tqdm import tqdm


VISDRONE_CLASSES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

SPLIT_MAPPING = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test-dev": "VisDrone2019-DET-test-dev",
    "test-challenge": "VisDrone2019-DET-test-challenge",
}


def link_or_copy_images(src_dir: Path, dst_dir: Path, copy_files: bool) -> None:
    if dst_dir.exists() or dst_dir.is_symlink():
        return
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    if copy_files:
        shutil.copytree(src_dir, dst_dir)
        return
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dst_dir), str(src_dir.resolve())],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        os.symlink(src_dir.resolve(), dst_dir, target_is_directory=True)


def convert_split(raw_root: Path, out_root: Path, split_name: str, folder_name: str, copy_files: bool) -> dict:
    raw_split = raw_root / folder_name
    img_src = raw_split / "images"
    ann_src = raw_split / "annotations"
    img_dst = out_root / "images" / split_name
    lbl_dst = out_root / "labels" / split_name

    if not img_src.exists():
        raise FileNotFoundError(f"Missing raw image directory: {img_src}")

    link_or_copy_images(img_src, img_dst, copy_files)
    image_paths = sorted(img_src.glob("*.jpg"))

    if not ann_src.exists():
        return {
            "split": split_name,
            "images": len(image_paths),
            "labeled_images": 0,
            "boxes": 0,
            "ignored_boxes": 0,
        }

    lbl_dst.mkdir(parents=True, exist_ok=True)
    if not copy_files:
        raw_lbl_link = raw_split / "labels"
        if not raw_lbl_link.exists() and not raw_lbl_link.is_symlink():
            link_or_copy_images(lbl_dst, raw_lbl_link, False)
    total_boxes = 0
    ignored_boxes = 0
    labeled_images = 0

    for img_path in tqdm(image_paths, desc=f"Converting {split_name}", unit="img"):
        ann_path = ann_src / f"{img_path.stem}.txt"
        lbl_path = lbl_dst / f"{img_path.stem}.txt"
        if not ann_path.exists():
            lbl_path.write_text("", encoding="utf-8")
            continue

        with Image.open(img_path) as im:
            w_img, h_img = im.size

        yolo_lines = []
        with open(ann_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                parts = raw_line.strip().split(",")
                if len(parts) < 6:
                    continue
                x, y, w, h, score, cls_id = map(int, parts[:6])
                if cls_id < 1 or cls_id > 10 or w <= 0 or h <= 0:
                    ignored_boxes += 1
                    continue
                x1 = max(0.0, min(float(x), float(w_img)))
                y1 = max(0.0, min(float(y), float(h_img)))
                x2 = max(0.0, min(float(x + w), float(w_img)))
                y2 = max(0.0, min(float(y + h), float(h_img)))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    ignored_boxes += 1
                    continue
                xc = (x1 + bw / 2.0) / w_img
                yc = (y1 + bh / 2.0) / h_img
                wn = bw / w_img
                hn = bh / h_img
                yolo_lines.append(f"{cls_id - 1} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")
        total_boxes += len(yolo_lines)
        if yolo_lines:
            labeled_images += 1

    return {
        "split": split_name,
        "images": len(image_paths),
        "labeled_images": labeled_images,
        "boxes": total_boxes,
        "ignored_boxes": ignored_boxes,
    }


def write_dataset_yaml(yaml_path: Path, data_root: Path) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel_path = data_root.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        rel_path = data_root.resolve().as_posix()
    lines = [
        f"path: {rel_path}",
        "train: images/train",
        "val: images/val",
        "test: images/test-dev",
        "names:",
    ]
    for idx, name in VISDRONE_CLASSES.items():
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("../VisDrone_raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/visdrone"))
    parser.add_argument("--yaml-path", type=Path, default=Path("configs/visdrone.yaml"))
    parser.add_argument("--copy-images", action="store_true")
    args = parser.parse_args()

    out_root = args.out_dir.resolve()
    raw_root = args.raw_dir.resolve()

    for split_name, folder_name in SPLIT_MAPPING.items():
        stats = convert_split(raw_root, out_root, split_name, folder_name, args.copy_images)
        print(
            f"{stats['split']}: images={stats['images']}, "
            f"labeled={stats['labeled_images']}, boxes={stats['boxes']}, ignored={stats['ignored_boxes']}"
        )

    write_dataset_yaml(args.yaml_path, out_root)
    print(f"Dataset config written to {args.yaml_path}")


if __name__ == "__main__":
    main()
