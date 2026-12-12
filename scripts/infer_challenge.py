import argparse
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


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


def run_challenge_inference(
    weights_path: Path,
    images_dir: Path,
    pred_out_dir: Path,
    summary_json: Path,
    grid_fig_path: Path,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    augment: bool,
    device: int,
    export_zip: Path | None,
    skip_summary: bool,
) -> dict:
    model = YOLO(str(weights_path))
    img_paths = sorted(images_dir.glob("*.jpg"))
    pred_out_dir.mkdir(parents=True, exist_ok=True)

    class_counts = Counter()
    detections_per_image = []
    confidences = []
    small_count = 0
    medium_count = 0
    large_count = 0
    candidate_records = []

    t0 = time.perf_counter()
    batch_size = 4 if imgsz >= 1280 else 8

    for idx in tqdm(range(0, len(img_paths), batch_size), desc="Inferring test-challenge"):
        batch_paths = img_paths[idx : idx + batch_size]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            augment=augment,
            device=device,
            verbose=False,
        )
        for img_path, res in zip(batch_paths, results):
            lines = []
            num_det = 0
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                scores = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                num_det = len(scores)
                for (x1, y1, x2, y2), sc, c in zip(xyxy, scores, clss):
                    w = max(0.0, float(x2 - x1))
                    h = max(0.0, float(y2 - y1))
                    area = w * h
                    if area < 32 * 32:
                        small_count += 1
                    elif area < 96 * 96:
                        medium_count += 1
                    else:
                        large_count += 1
                    class_counts[c] += 1
                    confidences.append(float(sc))
                    lines.append(f"{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{sc:.4f},{c + 1},-1,-1")

            (pred_out_dir / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            detections_per_image.append(num_det)
            candidate_records.append((num_det, img_path))

    elapsed = time.perf_counter() - t0
    total_dets = int(sum(detections_per_image))
    arr_det = np.array(detections_per_image, dtype=float)
    arr_conf = np.array(confidences, dtype=float) if confidences else np.array([0.0])

    summary = {
        "weights": weights_path.as_posix(),
        "imgsz": imgsz,
        "conf": conf,
        "augment": augment,
        "num_images": len(img_paths),
        "total_detections": total_dets,
        "mean_detections_per_image": round(float(np.mean(arr_det)), 2),
        "median_detections_per_image": round(float(np.median(arr_det)), 2),
        "max_detections_per_image": int(np.max(arr_det)) if len(arr_det) else 0,
        "mean_confidence": round(float(np.mean(arr_conf)), 4),
        "median_confidence": round(float(np.median(arr_conf)), 4),
        "small_detections_lt32": small_count,
        "medium_detections_32_96": medium_count,
        "large_detections_gt96": large_count,
        "small_ratio": round(small_count / max(total_dets, 1), 4),
        "medium_ratio": round(medium_count / max(total_dets, 1), 4),
        "large_ratio": round(large_count / max(total_dets, 1), 4),
        "total_elapsed_sec": round(elapsed, 2),
        "avg_ms_per_image": round(elapsed * 1000.0 / max(len(img_paths), 1), 2),
        "fps": round(len(img_paths) / max(elapsed, 1e-6), 2),
        "class_counts": {CLASS_NAMES[i]: int(class_counts[i]) for i in range(len(CLASS_NAMES))},
        "confidence_hist": np.histogram(arr_conf, bins=20, range=(0.0, 1.0))[0].tolist(),
        "detections_per_image_hist": np.histogram(arr_det, bins=25, range=(0, 250))[0].tolist(),
    }

    if export_zip is not None:
        export_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(export_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for txt_path in sorted(pred_out_dir.glob("*.txt")):
                zf.write(txt_path, arcname=txt_path.name)
        print(f"Exported VisDrone submission archive to {export_zip} ({export_zip.stat().st_size / (1024 * 1024):.2f} MB)")

    if not skip_summary:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        candidate_records.sort(key=lambda x: x[0])
        n = len(candidate_records)
        pick_indices = [
            int(n * 0.25),
            int(n * 0.50),
            int(n * 0.72),
            int(n * 0.85),
            int(n * 0.94),
            int(n * 0.985),
        ]
        picked = [candidate_records[min(max(idx, 0), n - 1)] for idx in pick_indices]

        fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), dpi=200)
        for ax, (det_cnt, img_path) in zip(axes.flat, picked):
            res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, augment=augment, device=device, verbose=False)[0]
            plotted = res.plot(line_width=1, font_size=0.4, labels=True)
            rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(f"{img_path.stem} ({det_cnt} detections)", fontsize=10, fontweight="bold")
            ax.axis("off")

        fig.suptitle("Champion Model Qualitative Detections on VisDrone2019-DET test-challenge", fontsize=14, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        grid_fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(grid_fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

    print(
        f"test-challenge complete: {summary['total_detections']} detections across "
        f"{summary['num_images']} images ({summary['mean_detections_per_image']} det/img, "
        f"small_ratio={summary['small_ratio']:.3f}, {summary['fps']:.1f} FPS)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, default=Path("data/visdrone/images/test-challenge"))
    parser.add_argument("--out-dir", type=Path, default=Path("challenge_predictions"))
    parser.add_argument("--summary-json", type=Path, default=Path("results/metrics/challenge_summary.json"))
    parser.add_argument("--grid-fig", type=Path, default=Path("results/figures/10_test_challenge_detections.png"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--export-zip", type=Path, default=None)
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args()

    run_challenge_inference(
        args.weights,
        args.images_dir,
        args.out_dir,
        args.summary_json,
        args.grid_fig,
        args.imgsz,
        args.conf,
        args.iou,
        args.max_det,
        args.augment,
        args.device,
        args.export_zip,
        args.skip_summary,
    )


if __name__ == "__main__":
    main()
