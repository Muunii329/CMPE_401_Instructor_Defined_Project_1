import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image


CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def analyze_split(data_root: Path, split_name: str) -> dict:
    img_dir = data_root / "images" / split_name
    lbl_dir = data_root / "labels" / split_name
    img_paths = sorted(img_dir.glob("*.jpg"))

    class_counts = Counter()
    objects_per_image = []
    box_pixel_areas = []
    box_widths = []
    box_heights = []
    img_widths = []
    img_heights = []
    small_count = 0
    medium_count = 0
    large_count = 0

    for img_path in img_paths:
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        img_widths.append(w_img)
        img_heights.append(h_img)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        objects_per_image.append(len(lines))

        for line in lines:
            parts = line.split()
            cls_id = int(parts[0])
            bw = float(parts[3]) * w_img
            bh = float(parts[4]) * h_img
            area = bw * bh
            class_counts[cls_id] += 1
            box_pixel_areas.append(area)
            box_widths.append(bw)
            box_heights.append(bh)
            if area < 32 * 32:
                small_count += 1
            elif area < 96 * 96:
                medium_count += 1
            else:
                large_count += 1

    total_boxes = sum(class_counts.values())
    result = {
        "split": split_name,
        "num_images": len(img_paths),
        "total_boxes": total_boxes,
        "mean_img_width": float(np.mean(img_widths)) if img_widths else 0.0,
        "mean_img_height": float(np.mean(img_heights)) if img_heights else 0.0,
        "min_img_width": int(np.min(img_widths)) if img_widths else 0,
        "max_img_width": int(np.max(img_widths)) if img_widths else 0,
        "min_img_height": int(np.min(img_heights)) if img_heights else 0,
        "max_img_height": int(np.max(img_heights)) if img_heights else 0,
    }

    if total_boxes > 0:
        arr_obj = np.array(objects_per_image, dtype=float)
        arr_area = np.array(box_pixel_areas, dtype=float)
        arr_w = np.array(box_widths, dtype=float)
        arr_h = np.array(box_heights, dtype=float)
        result.update(
            {
                "mean_objects_per_image": float(np.mean(arr_obj)),
                "median_objects_per_image": float(np.median(arr_obj)),
                "max_objects_per_image": int(np.max(arr_obj)),
                "objects_per_image_p90": float(np.percentile(arr_obj, 90)),
                "mean_box_width_px": float(np.mean(arr_w)),
                "mean_box_height_px": float(np.mean(arr_h)),
                "median_box_area_px2": float(np.median(arr_area)),
                "small_objects_lt32": small_count,
                "medium_objects_32_96": medium_count,
                "large_objects_gt96": large_count,
                "small_ratio": small_count / total_boxes,
                "medium_ratio": medium_count / total_boxes,
                "large_ratio": large_count / total_boxes,
                "class_counts": {CLASS_NAMES[i]: int(class_counts[i]) for i in range(len(CLASS_NAMES))},
                "objects_per_image_hist": np.histogram(arr_obj, bins=30, range=(0, 300))[0].tolist(),
                "box_sqrt_area_hist": np.histogram(np.sqrt(arr_area), bins=40, range=(0, 200))[0].tolist(),
            }
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/visdrone"))
    parser.add_argument("--out-json", type=Path, default=Path("results/eda/dataset_stats.json"))
    args = parser.parse_args()

    stats = {}
    for split in ["train", "val", "test-dev", "test-challenge"]:
        stats[split] = analyze_split(args.data_dir, split)
        s = stats[split]
        print(
            f"{split}: imgs={s['num_images']}, boxes={s['total_boxes']}, "
            f"avg_res={s['mean_img_width']:.0f}x{s['mean_img_height']:.0f}, "
            f"small_ratio={s.get('small_ratio', 0.0):.3f}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved EDA stats to {args.out_json}")


if __name__ == "__main__":
    main()
