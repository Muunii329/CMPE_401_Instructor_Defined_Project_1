import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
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


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_yaml(data_yaml_path: Path, runtime_dir: Path) -> Path:
    cfg = load_yaml(data_yaml_path)
    raw_path = Path(cfg["path"])
    if not raw_path.is_absolute():
        raw_path = (Path.cwd() / raw_path).resolve()
    cfg["path"] = raw_path.as_posix()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = runtime_dir / "visdrone_eval_resolved.yaml"
    with open(resolved_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return resolved_path


def get_model_complexity(model: YOLO, imgsz: int) -> tuple[float, float]:
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    gflops = 0.0
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(model.model, imgsz=imgsz))
    except Exception:
        gflops = 0.0
    return round(params_m, 3), round(gflops, 2)


def evaluate_split(
    weights_path: Path,
    data_yaml: Path,
    split: str,
    imgsz: int,
    batch: int,
    device: int,
    augment: bool,
    eval_tag: str,
    runs_dir: Path,
) -> tuple[dict, dict]:
    model = YOLO(str(weights_path))
    params_m, gflops = get_model_complexity(model, imgsz)
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=2,
        augment=augment,
        plots=True,
        save_json=False,
        project=str((runs_dir / "eval").resolve()),
        name=f"{eval_tag}_{split}",
        exist_ok=True,
        verbose=False,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    map75 = float(metrics.box.map75)

    speed = metrics.speed
    preprocess_ms = float(speed.get("preprocess", 0.0))
    inference_ms = float(speed.get("inference", 0.0))
    postprocess_ms = float(speed.get("postprocess", 0.0))
    total_ms = preprocess_ms + inference_ms + postprocess_ms
    fps = 1000.0 / total_ms if total_ms > 0 else 0.0
    infer_fps = 1000.0 / inference_ms if inference_ms > 0 else 0.0

    summary = {
        "eval_tag": eval_tag,
        "split": split,
        "imgsz": imgsz,
        "augment": augment,
        "params_m": params_m,
        "gflops": gflops,
        "weights_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP75": round(map75, 4),
        "mAP50_95": round(map50_95, 4),
        "preprocess_ms": round(preprocess_ms, 2),
        "inference_ms": round(inference_ms, 2),
        "postprocess_ms": round(postprocess_ms, 2),
        "total_ms": round(total_ms, 2),
        "fps_e2e": round(fps, 1),
        "fps_infer": round(infer_fps, 1),
    }

    per_class = {"eval_tag": eval_tag, "split": split}
    ap50_arr = metrics.box.ap50
    ap_arr = metrics.box.ap
    for idx, cname in enumerate(CLASS_NAMES):
        per_class[f"{cname}_ap50"] = round(float(ap50_arr[idx]), 4) if idx < len(ap50_arr) else 0.0
        per_class[f"{cname}_ap50_95"] = round(float(ap_arr[idx]), 4) if idx < len(ap_arr) else 0.0

    cm_src = runs_dir / "eval" / f"{eval_tag}_{split}" / "confusion_matrix_normalized.png"
    if cm_src.exists():
        cm_dst = Path("results/metrics/confusion_matrices") / f"{eval_tag}_{split}_cm_norm.png"
        cm_dst.parent.mkdir(parents=True, exist_ok=True)
        cm_dst.write_bytes(cm_src.read_bytes())

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary, per_class


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.clip(union, 1e-6, None)


def evaluate_scale_recall(
    weights_path: Path,
    data_root: Path,
    split: str,
    imgsz: int,
    device: int,
    exp_name: str,
    conf: float = 0.25,
    iou_thresh: float = 0.5,
) -> dict:
    model = YOLO(str(weights_path))
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    img_paths = sorted(img_dir.glob("*.jpg"))

    totals = {"small": 0, "medium": 0, "large": 0}
    matched = {"small": 0, "medium": 0, "large": 0}

    for i in range(0, len(img_paths), 16):
        batch_paths = img_paths[i : i + 16]
        preds = model.predict(
            source=[str(p) for p in batch_paths],
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
        )
        for img_path, pred in zip(batch_paths, preds):
            with Image.open(img_path) as im:
                w_img, h_img = im.size
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            gt_boxes = []
            gt_cls = []
            gt_scales = []
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2.0) * w_img
                y1 = (yc - bh / 2.0) * h_img
                x2 = (xc + bw / 2.0) * w_img
                y2 = (yc + bh / 2.0) * h_img
                area = (x2 - x1) * (y2 - y1)
                if area < 32 * 32:
                    sc = "small"
                elif area < 96 * 96:
                    sc = "medium"
                else:
                    sc = "large"
                gt_boxes.append([x1, y1, x2, y2])
                gt_cls.append(c)
                gt_scales.append(sc)
                totals[sc] += 1

            if not gt_boxes or pred.boxes is None or len(pred.boxes) == 0:
                continue

            gt_arr = np.array(gt_boxes, dtype=np.float32)
            gt_cls_arr = np.array(gt_cls, dtype=np.int32)
            pred_arr = pred.boxes.xyxy.cpu().numpy().astype(np.float32)
            pred_cls_arr = pred.boxes.cls.cpu().numpy().astype(np.int32)

            iou_mat = box_iou_matrix(gt_arr, pred_arr)
            used_pred = set()
            for g_idx in range(len(gt_arr)):
                best_p = -1
                best_iou = iou_thresh
                for p_idx in range(len(pred_arr)):
                    if p_idx in used_pred:
                        continue
                    if pred_cls_arr[p_idx] == gt_cls_arr[g_idx] and iou_mat[g_idx, p_idx] >= best_iou:
                        best_iou = float(iou_mat[g_idx, p_idx])
                        best_p = p_idx
                if best_p != -1:
                    used_pred.add(best_p)
                    matched[gt_scales[g_idx]] += 1

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "exp_name": exp_name,
        "split": split,
        "imgsz": imgsz,
        "small_total": totals["small"],
        "small_recall": round(matched["small"] / max(totals["small"], 1), 4),
        "medium_total": totals["medium"],
        "medium_recall": round(matched["medium"] / max(totals["medium"], 1), 4),
        "large_total": totals["large"],
        "large_recall": round(matched["large"] / max(totals["large"], 1), 4),
        "overall_recall": round(sum(matched.values()) / max(sum(totals.values()), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/visdrone"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    defaults = cfg["defaults"]
    data_yaml = resolve_data_yaml(Path(defaults["data"]), args.runs_dir)

    metrics_dir = Path("results/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = metrics_dir / "run_meta"

    val_rows = []
    val_class_rows = []
    test_rows = []
    test_class_rows = []
    scale_rows = []

    for exp_name, exp_cfg in cfg["experiments"].items():
        weights_path = Path("models") / f"{exp_name}.pt"
        if not weights_path.exists():
            continue
        merged = {**defaults, **exp_cfg}
        imgsz = int(merged["imgsz"])
        eval_batch = 8 if imgsz >= 960 else 16

        meta_path = meta_dir / f"{exp_name}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        print(f"Evaluating {exp_name} on val (imgsz={imgsz})...")
        v_sum, v_cls = evaluate_split(weights_path, data_yaml, "val", imgsz, eval_batch, args.device, False, exp_name, args.runs_dir)
        v_sum.update(
            {
                "exp_name": exp_name,
                "group": merged.get("group", ""),
                "stage": merged.get("stage", ""),
                "label": merged.get("label", exp_name),
                "model": merged["model"],
                "train_time_min": meta.get("train_time_min", 0.0),
            }
        )
        val_rows.append(v_sum)
        val_class_rows.append({"exp_name": exp_name, "label": merged.get("label", exp_name), **v_cls})

        print(f"Evaluating {exp_name} on test-dev (imgsz={imgsz})...")
        t_sum, t_cls = evaluate_split(weights_path, data_yaml, "test", imgsz, eval_batch, args.device, False, exp_name, args.runs_dir)
        t_sum.update(
            {
                "exp_name": exp_name,
                "group": merged.get("group", ""),
                "stage": merged.get("stage", ""),
                "label": merged.get("label", exp_name),
                "model": merged["model"],
                "train_time_min": meta.get("train_time_min", 0.0),
            }
        )
        test_rows.append(t_sum)
        test_class_rows.append({"exp_name": exp_name, "label": merged.get("label", exp_name), **t_cls})

        print(f"Computing scale-stratified recall for {exp_name} on val...")
        s_row = evaluate_scale_recall(weights_path, args.data_dir, "val", imgsz, args.device, exp_name)
        s_row["label"] = merged.get("label", exp_name)
        scale_rows.append(s_row)

    val_df = pd.DataFrame(val_rows)
    test_df = pd.DataFrame(test_rows)

    if len(val_df) > 0:
        best_row = val_df.sort_values("mAP50_95", ascending=False).iloc[0]
        champ_name = best_row["exp_name"]
        champ_weights = Path("models") / f"{champ_name}.pt"

        for infer_sz, aug, suffix in [(1280, False, "infer1280"), (1280, True, "infer1280_tta")]:
            tag = f"{champ_name}_{suffix}"
            print(f"Running inference-time ablation {tag} on val and test-dev...")
            try:
                v_s, v_c = evaluate_split(champ_weights, data_yaml, "val", infer_sz, 4, args.device, aug, tag, args.runs_dir)
                v_s.update(
                    {
                        "exp_name": tag,
                        "group": "inference_ablation",
                        "stage": f"Inference Optimization ({suffix})",
                        "label": f"{best_row['label']} + {suffix}",
                        "model": best_row["model"],
                        "train_time_min": best_row["train_time_min"],
                    }
                )
                val_rows.append(v_s)
                val_class_rows.append({"exp_name": tag, "label": v_s["label"], **v_c})

                t_s, t_c = evaluate_split(champ_weights, data_yaml, "test", infer_sz, 4, args.device, aug, tag, args.runs_dir)
                t_s.update(
                    {
                        "exp_name": tag,
                        "group": "inference_ablation",
                        "stage": f"Inference Optimization ({suffix})",
                        "label": f"{best_row['label']} + {suffix}",
                        "model": best_row["model"],
                        "train_time_min": best_row["train_time_min"],
                    }
                )
                test_rows.append(t_s)
                test_class_rows.append({"exp_name": tag, "label": t_s["label"], **t_c})
            except Exception as exc:
                print(f"Skipping {tag} due to unsupported option or error: {exc}")

    pd.DataFrame(val_rows).to_csv(metrics_dir / "all_experiments_summary.csv", index=False)
    pd.DataFrame(val_class_rows).to_csv(metrics_dir / "val_per_class_ap.csv", index=False)
    pd.DataFrame(test_rows).to_csv(metrics_dir / "test_dev_summary.csv", index=False)
    pd.DataFrame(test_class_rows).to_csv(metrics_dir / "test_dev_per_class_ap.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(metrics_dir / "scale_analysis.csv", index=False)
    print("Saved all evaluation metrics to results/metrics/")


if __name__ == "__main__":
    main()
