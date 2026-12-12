import argparse
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#17becf",
    "#e377c2",
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def load_history(exp_name: str) -> pd.DataFrame | None:
    path = Path("results/metrics/training_histories") / f"{exp_name}_results.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def plot_eda(eda_json: Path, out_path: Path) -> None:
    stats = json.loads(eda_json.read_text(encoding="utf-8"))
    tr = stats["train"]
    va = stats["val"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=220)

    classes = list(tr["class_counts"].keys())
    counts = [tr["class_counts"][c] for c in classes]
    order = np.argsort(counts)[::-1]
    sorted_classes = [classes[i] for i in order]
    sorted_counts = [counts[i] for i in order]

    bars = axes[0, 0].barh(sorted_classes[::-1], sorted_counts[::-1], color="#2a6f97")
    axes[0, 0].set_title(f"Training Set Class Distribution ({tr['total_boxes']:,} Instances)")
    axes[0, 0].set_xlabel("Number of Ground Truth Bounding Boxes")
    for bar, val in zip(bars, sorted_counts[::-1]):
        axes[0, 0].text(val + max(sorted_counts) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8)
    axes[0, 0].set_xlim(0, max(sorted_counts) * 1.18)

    splits = ["Train", "Val", "Test-Dev"]
    small_vals = [stats[k]["small_ratio"] * 100 for k in ["train", "val", "test-dev"]]
    med_vals = [stats[k]["medium_ratio"] * 100 for k in ["train", "val", "test-dev"]]
    large_vals = [stats[k]["large_ratio"] * 100 for k in ["train", "val", "test-dev"]]

    x = np.arange(len(splits))
    w = 0.52
    axes[0, 1].bar(x, small_vals, w, label="Small (< 32x32 px)", color="#d62728")
    axes[0, 1].bar(x, med_vals, w, bottom=small_vals, label="Medium (32x32 to 96x96 px)", color="#ff9f1c")
    axes[0, 1].bar(
        x,
        large_vals,
        w,
        bottom=np.array(small_vals) + np.array(med_vals),
        label="Large (> 96x96 px)",
        color="#2ec4b6",
    )
    for i in range(len(splits)):
        axes[0, 1].text(i, small_vals[i] / 2, f"{small_vals[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        axes[0, 1].text(i, small_vals[i] + med_vals[i] / 2, f"{med_vals[i]:.1f}%", ha="center", va="center", color="black", fontweight="bold", fontsize=9)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(splits)
    axes[0, 1].set_ylabel("Percentage of Objects (%)")
    axes[0, 1].set_title("Object Scale Breakdown Across VisDrone Splits")
    axes[0, 1].set_ylim(0, 126)
    axes[0, 1].legend(loc="upper center", ncol=3, fontsize=8)

    obj_hist = np.array(tr["objects_per_image_hist"])
    obj_bins = np.linspace(0, 300, len(obj_hist) + 1)
    centers = 0.5 * (obj_bins[:-1] + obj_bins[1:])
    axes[1, 0].bar(centers, obj_hist, width=(obj_bins[1] - obj_bins[0]) * 0.9, color="#457b9d", edgecolor="white")
    axes[1, 0].axvline(tr["mean_objects_per_image"], color="#e63946", linestyle="--", linewidth=2, label=f"Mean: {tr['mean_objects_per_image']:.1f}")
    axes[1, 0].axvline(tr["median_objects_per_image"], color="#2a9d8f", linestyle=":", linewidth=2, label=f"Median: {tr['median_objects_per_image']:.1f}")
    axes[1, 0].set_title("Scene Density Distribution (Objects per Training Image)")
    axes[1, 0].set_xlabel("Annotated Objects per Image")
    axes[1, 0].set_ylabel("Image Count")
    axes[1, 0].legend(fontsize=9)

    sqrt_hist = np.array(tr["box_sqrt_area_hist"])
    sqrt_bins = np.linspace(0, 200, len(sqrt_hist) + 1)
    sqrt_centers = 0.5 * (sqrt_bins[:-1] + sqrt_bins[1:])
    axes[1, 1].bar(sqrt_centers, sqrt_hist, width=(sqrt_bins[1] - sqrt_bins[0]) * 0.9, color="#6d597a", edgecolor="white")
    axes[1, 1].axvline(32, color="#e63946", linestyle="--", linewidth=2, label="Small Threshold (32 px)")
    axes[1, 1].axvline(96, color="#2a9d8f", linestyle=":", linewidth=2, label="Large Threshold (96 px)")
    axes[1, 1].set_title("Object Characteristic Size Distribution (sqrt of Box Area)")
    axes[1, 1].set_xlabel("Bounding Box sqrt(Width x Height) in Pixels")
    axes[1, 1].set_ylabel("Instance Count")
    axes[1, 1].legend(fontsize=9)

    fig.suptitle(
        f"VisDrone2019-DET Exploratory Data Analysis (Train: {tr['num_images']:,} imgs, Val: {va['num_images']:,} imgs)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_fitting(exp_name: str, out_path: Path) -> None:
    df = load_history(exp_name)
    if df is None:
        return

    epochs = df["epoch"]
    close_start = max(int(epochs.max()) - 4, 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=220)

    axes[0, 0].plot(epochs, df["train/box_loss"], label="Train Box Loss", color="#1f77b4", linewidth=2)
    axes[0, 0].plot(epochs, df["val/box_loss"], label="Val Box Loss", color="#d62728", linewidth=2, linestyle="--")
    axes[0, 0].axvspan(close_start, epochs.max(), color="#f4a261", alpha=0.14, label="Mosaic Closed (Last 5 ep)")
    axes[0, 0].set_title("Bounding Box Regression Loss (CIoU)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(epochs, df["train/cls_loss"], label="Train Cls Loss", color="#2a9d8f", linewidth=2)
    axes[0, 1].plot(epochs, df["val/cls_loss"], label="Val Cls Loss", color="#e76f51", linewidth=2, linestyle="--")
    axes[0, 1].axvspan(close_start, epochs.max(), color="#f4a261", alpha=0.14, label="Mosaic Closed")
    axes[0, 1].set_title("Classification Loss (BCE)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(fontsize=8)

    tr_total = df["train/box_loss"] + df["train/cls_loss"] + df["train/dfl_loss"]
    va_total = df["val/box_loss"] + df["val/cls_loss"] + df["val/dfl_loss"]
    gap = va_total - tr_total

    axes[1, 0].plot(epochs, tr_total, label="Train Total Loss", color="#264653", linewidth=2)
    axes[1, 0].plot(epochs, va_total, label="Val Total Loss", color="#e63946", linewidth=2, linestyle="--")
    axes[1, 0].axvspan(close_start, epochs.max(), color="#f4a261", alpha=0.14)
    axes[1, 0].set_title("Combined Total Loss (Box + Cls + DFL)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Total Loss")
    axes[1, 0].legend(fontsize=8)

    ax_r = axes[1, 1]
    l1 = ax_r.plot(epochs, df["metrics/mAP50(B)"], label="Val mAP@50", color="#1d3557", linewidth=2.2)
    l2 = ax_r.plot(epochs, df["metrics/mAP50-95(B)"], label="Val mAP@50:95", color="#457b9d", linewidth=2.2)
    ax_r.set_xlabel("Epoch")
    ax_r.set_ylabel("Validation mAP")
    ax_r.set_title("Validation mAP Progression and Generalization Gap")

    ax_gap = ax_r.twinx()
    ax_gap.spines["top"].set_visible(False)
    l3 = ax_gap.plot(epochs, gap, label="Val minus Train Total Loss", color="#d62728", linestyle=":", linewidth=2)
    ax_gap.set_ylabel("Generalization Gap (Val - Train Loss)", color="#d62728")
    ax_gap.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax_r.legend(lines, labels, loc="center right", fontsize=8)

    fig.suptitle("Part I & II: YOLO11n Baseline (640px) Training Dynamics and Fitting Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_iterative_loss_comparison(iterative_exps: list[tuple[str, str]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=220)
    for idx, (exp_name, label) in enumerate(iterative_exps):
        df = load_history(exp_name)
        if df is None:
            continue
        color = PALETTE[idx % len(PALETTE)]
        ep = df["epoch"]
        axes[0, 0].plot(ep, df["val/box_loss"], label=label, color=color, linewidth=2)
        axes[0, 1].plot(ep, df["val/cls_loss"], label=label, color=color, linewidth=2)
        axes[1, 0].plot(ep, df["metrics/mAP50(B)"], label=label, color=color, linewidth=2)
        axes[1, 1].plot(ep, df["metrics/mAP50-95(B)"], label=label, color=color, linewidth=2)

    axes[0, 0].set_title("Validation Box Loss Across Improvement Cycles")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Val Box Loss")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("Validation Classification Loss Across Improvement Cycles")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Val Cls Loss")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].set_title("Validation mAP@50 Learning Curves")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("mAP@50")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].set_title("Validation mAP@50:95 Learning Curves")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP@50:95")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("Part III & IV: Controlled Improvement Cycles Training and Validation Trajectory", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_iterative_metrics(val_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    keep_order = [
        "exp01_yolo11n_640_baseline",
        "exp02_yolo11s_640_capacity",
        "exp03_yolo11s_960_resolution",
        "exp04_yolo11s_960_optimized",
        "exp08_yolo26s_960_optimized",
        "exp04_yolo11s_960_optimized_infer1280",
        "exp08_yolo26s_960_optimized_infer1280",
    ]
    iter_val = val_df[val_df["exp_name"].isin(keep_order)].copy()
    iter_test = test_df[test_df["exp_name"].isin(keep_order)].copy()
    if len(iter_val) == 0:
        return
    iter_val["order"] = iter_val["exp_name"].apply(lambda e: keep_order.index(e))
    iter_test["order"] = iter_test["exp_name"].apply(lambda e: keep_order.index(e))
    iter_val = iter_val.sort_values("order")
    iter_test = iter_test.sort_values("order")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=220)
    labels = iter_val["label"].tolist()
    x = np.arange(len(labels))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, iter_val["mAP50"], w, label="Val mAP@50", color="#1d3557")
    b2 = axes[0].bar(x + w / 2, iter_test["mAP50"], w, label="Test-Dev mAP@50", color="#457b9d")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    axes[0].set_ylabel("mAP@50")
    axes[0].set_title("mAP@50 Progression Across Cycles (Val vs Test-Dev)")
    axes[0].set_ylim(0, max(iter_val["mAP50"].max(), iter_test["mAP50"].max()) * 1.16)
    axes[0].legend()

    b3 = axes[1].bar(x - w / 2, iter_val["mAP50_95"], w, label="Val mAP@50:95", color="#2a9d8f")
    b4 = axes[1].bar(x + w / 2, iter_test["mAP50_95"], w, label="Test-Dev mAP@50:95", color="#e76f51")
    for bars in [b3, b4]:
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    axes[1].set_ylabel("mAP@50:95")
    axes[1].set_title("mAP@50:95 Progression Across Cycles (Val vs Test-Dev)")
    axes[1].set_ylim(0, max(iter_val["mAP50_95"].max(), iter_test["mAP50_95"].max()) * 1.16)
    axes[1].legend()

    fig.suptitle("Iterative Model Improvement Quantitative Gains on Validation and Held-Out Test-Dev", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_ap(val_cls_df: pd.DataFrame, selected_exps: list[str], out_path: Path) -> None:
    sub = val_cls_df[val_cls_df["exp_name"].isin(selected_exps)].copy()
    sub["order"] = sub["exp_name"].apply(lambda e: selected_exps.index(e))
    sub = sub.sort_values("order")
    if len(sub) == 0:
        return

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=220)
    x = np.arange(len(CLASS_NAMES))
    n = len(sub)
    w = 0.78 / max(n, 1)

    for i, (_, row) in enumerate(sub.iterrows()):
        vals = [row[f"{c}_ap50"] for c in CLASS_NAMES]
        offset = (i - (n - 1) / 2.0) * w
        ax.bar(x + offset, vals, w, label=row["label"], color=PALETTE[i % len(PALETTE)])

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right", fontsize=9.5)
    ax.set_ylabel("Per-Class AP@50 (Validation Set)")
    ax.set_title("Per-Class Detection AP@50 Comparison Across Optimization Stages")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_scale_recall(scale_df: pd.DataFrame, out_path: Path) -> None:
    iter_names = [
        "exp01_yolo11n_640_baseline",
        "exp02_yolo11s_640_capacity",
        "exp03_yolo11s_960_resolution",
        "exp04_yolo11s_960_optimized",
        "exp08_yolo26s_960_optimized",
        "exp04_yolo11s_960_optimized_infer1280",
        "exp08_yolo26s_960_optimized_infer1280",
    ]
    sub = scale_df[scale_df["exp_name"].isin(iter_names)].copy()
    if len(sub) == 0:
        return
    sub["order"] = sub["exp_name"].apply(lambda e: iter_names.index(e))
    sub = sub.sort_values("order")

    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=220)
    x = np.arange(len(sub))
    w = 0.25

    b1 = ax.bar(x - w, sub["small_recall"], w, label="Small (< 32x32 px)", color="#e63946")
    b2 = ax.bar(x, sub["medium_recall"], w, label="Medium (32x32 to 96x96 px)", color="#f4a261")
    b3 = ax.bar(x + w, sub["large_recall"], w, label="Large (> 96x96 px)", color="#2a9d8f")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(sub["label"], rotation=16, ha="right", fontsize=9)
    ax.set_ylabel("Recall at IoU=0.50 (conf >= 0.25)")
    ax.set_title("Object Scale Stratified Recall Analysis on VisDrone Validation Set")
    ax.set_ylim(0, 1.14)
    ax.legend(loc="upper center", ncol=3, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_multiversion(val_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    mv_names = [
        "exp05_yolov8s_640_compare",
        "exp06_yolov10s_640_compare",
        "exp02_yolo11s_640_capacity",
        "exp07_yolo26s_640_compare",
    ]
    v_sub = val_df[val_df["exp_name"].isin(mv_names)].copy()
    t_sub = test_df[test_df["exp_name"].isin(mv_names)].copy()
    if len(v_sub) == 0:
        return
    v_sub["order"] = v_sub["exp_name"].apply(lambda e: mv_names.index(e))
    t_sub["order"] = t_sub["exp_name"].apply(lambda e: mv_names.index(e))
    v_sub = v_sub.sort_values("order")
    t_sub = t_sub.sort_values("order")

    short_names = ["YOLOv8s", "YOLOv10s", "YOLO11s", "YOLO26s"][: len(v_sub)]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), dpi=220)

    x = np.arange(len(short_names))
    w = 0.2
    axes[0].bar(x - 1.5 * w, v_sub["mAP50"], w, label="Val mAP@50", color="#1d3557")
    axes[0].bar(x - 0.5 * w, t_sub["mAP50"], w, label="Test-Dev mAP@50", color="#457b9d")
    axes[0].bar(x + 0.5 * w, v_sub["mAP50_95"], w, label="Val mAP@50:95", color="#2a9d8f")
    axes[0].bar(x + 1.5 * w, t_sub["mAP50_95"], w, label="Test-Dev mAP@50:95", color="#e76f51")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_ylabel("mAP Score")
    axes[0].set_title("Accuracy Across YOLO Generations (640px)")
    axes[0].set_ylim(0, 0.48)
    axes[0].legend(loc="upper center", ncol=2, fontsize=8)

    colors = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    offsets = [(-95, 10), (8, 8), (-85, 10), (8, -18)]
    for i, (_, row) in enumerate(v_sub.iterrows()):
        axes[1].scatter(
            row["fps_infer"],
            row["mAP50_95"],
            s=row["params_m"] * 38,
            color=colors[i % len(colors)],
            alpha=0.85,
            edgecolors="black",
            linewidth=1.2,
            label=f"{short_names[i]} ({row['params_m']:.1f}M)",
        )
        axes[1].annotate(
            f"{short_names[i]}\n({row['mAP50_95']:.3f}, {row['fps_infer']:.0f} FPS)",
            (row["fps_infer"], row["mAP50_95"]),
            textcoords="offset points",
            xytext=offsets[i % len(offsets)],
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xlabel("GPU Inference Speed (FPS)")
    axes[1].set_ylabel("Validation mAP@50:95")
    axes[1].set_title("Speed vs Accuracy Trade-off (Bubble = Params)")
    axes[1].margins(0.28)

    axes[2].bar(x - w, v_sub["precision"], w, label="Precision", color="#3a86ff")
    axes[2].bar(x, v_sub["recall"], w, label="Recall", color="#ff006e")
    axes[2].bar(x + w, v_sub["f1"], w, label="F1 Score", color="#8338ec")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_names)
    axes[2].set_ylabel("Score")
    axes[2].set_title("Precision, Recall, and F1 Comparison (Val)")
    axes[2].set_ylim(0, 0.72)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Part V: Controlled Multi-Version YOLO Benchmark at 640x640 (20 Epochs, Seed 42)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_comparison(baseline_exp: str, champ_exp: str, out_path: Path) -> None:
    cm1 = Path("results/metrics/confusion_matrices") / f"{baseline_exp}_val_cm_norm.png"
    cm2 = Path("results/metrics/confusion_matrices") / f"{champ_exp}_val_cm_norm.png"
    if not cm1.exists() or not cm2.exists():
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), dpi=200)
    axes[0].imshow(mpimg.imread(cm1))
    axes[0].set_title(f"Baseline Normalized Confusion Matrix ({baseline_exp})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(mpimg.imread(cm2))
    axes[1].set_title(f"Best Model Normalized Confusion Matrix ({champ_exp})", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle("Confusion Matrix Comparison: Baseline vs Optimized High-Resolution Model", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_gt_boxes(img_bgr: np.ndarray, lbl_path: Path) -> np.ndarray:
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    if not lbl_path.exists():
        return vis
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (46, 204, 113), 2)
    return vis


def plot_qualitative_val(
    baseline_weights: Path,
    champ_weights: Path,
    champ_imgsz: int,
    data_dir: Path,
    out_path: Path,
    device: int,
) -> None:
    img_dir = data_dir / "images" / "val"
    lbl_dir = data_dir / "labels" / "val"

    candidates = []
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        lines = [ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if 45 <= len(lines) <= 130:
            img_path = img_dir / f"{lbl_path.stem}.jpg"
            if img_path.exists():
                candidates.append((len(lines), img_path, lbl_path))
    candidates.sort(key=lambda x: x[0])
    if len(candidates) < 3:
        return

    picks = [candidates[len(candidates) // 5], candidates[len(candidates) // 2], candidates[int(len(candidates) * 0.85)]]
    base_model = YOLO(str(baseline_weights))
    champ_model = YOLO(str(champ_weights))

    fig, axes = plt.subplots(3, 3, figsize=(18, 13.5), dpi=200)
    col_titles = [
        "Ground Truth Annotations",
        "Baseline (YOLO11n @ 640px)",
        f"Champion Model ({champ_weights.stem} @ {champ_imgsz}px)",
    ]

    for r_idx, (gt_cnt, img_path, lbl_path) in enumerate(picks):
        img_bgr = cv2.imread(str(img_path))
        gt_vis = draw_gt_boxes(img_bgr, lbl_path)
        res_base = base_model.predict(source=str(img_path), imgsz=640, conf=0.25, device=device, verbose=False)[0]
        res_champ = champ_model.predict(source=str(img_path), imgsz=champ_imgsz, conf=0.25, device=device, verbose=False)[0]

        n_base = len(res_base.boxes) if res_base.boxes is not None else 0
        n_champ = len(res_champ.boxes) if res_champ.boxes is not None else 0

        vis_list = [
            (cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), f"GT: {gt_cnt} objects"),
            (cv2.cvtColor(res_base.plot(line_width=1, labels=False), cv2.COLOR_BGR2RGB), f"Detected: {n_base}"),
            (cv2.cvtColor(res_champ.plot(line_width=1, labels=False), cv2.COLOR_BGR2RGB), f"Detected: {n_champ}"),
        ]

        for c_idx, (rgb, sub_txt) in enumerate(vis_list):
            ax = axes[r_idx, c_idx]
            ax.imshow(rgb)
            title = f"{col_titles[c_idx]} | {sub_txt}" if r_idx == 0 else sub_txt
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")

    fig.suptitle("Qualitative Detection Comparison on Dense VisDrone Validation Scenes", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_challenge_distribution(challenge_json: Path, eda_json: Path, out_path: Path) -> None:
    if not challenge_json.exists() or not eda_json.exists():
        return
    ch = json.loads(challenge_json.read_text(encoding="utf-8"))
    eda = json.loads(eda_json.read_text(encoding="utf-8"))["train"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    tr_total = max(eda["total_boxes"], 1)
    ch_total = max(ch["total_detections"], 1)
    tr_pct = [eda["class_counts"][c] / tr_total * 100.0 for c in CLASS_NAMES]
    ch_pct = [ch["class_counts"][c] / ch_total * 100.0 for c in CLASS_NAMES]

    x = np.arange(len(CLASS_NAMES))
    w = 0.38
    axes[0].bar(x - w / 2, tr_pct, w, label="Train GT Share (%)", color="#457b9d")
    axes[0].bar(x + w / 2, ch_pct, w, label="Challenge Pred Share (%)", color="#e76f51")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_NAMES, rotation=28, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Share of Total Objects (%)")
    axes[0].set_title("Class Prior Alignment (Train GT vs Challenge Preds)")
    axes[0].legend(fontsize=8)

    conf_hist = np.array(ch["confidence_hist"])
    conf_bins = np.linspace(0.0, 1.0, len(conf_hist) + 1)
    conf_centers = 0.5 * (conf_bins[:-1] + conf_bins[1:])
    axes[1].bar(conf_centers, conf_hist, width=(conf_bins[1] - conf_bins[0]) * 0.9, color="#2a9d8f", edgecolor="white")
    axes[1].axvline(ch["mean_confidence"], color="#e63946", linestyle="--", linewidth=2, label=f"Mean: {ch['mean_confidence']:.2f}")
    axes[1].set_title("Challenge Prediction Confidence Distribution")
    axes[1].set_xlabel("Confidence Score")
    axes[1].set_ylabel("Detection Count")
    axes[1].legend(fontsize=8.5)

    scales = ["Small (<32px)", "Medium (32 to 96px)", "Large (>96px)"]
    vals = [ch["small_ratio"] * 100, ch["medium_ratio"] * 100, ch["large_ratio"] * 100]
    bars = axes[2].bar(scales, vals, color=["#d62728", "#ff9f1c", "#2ec4b6"], width=0.55)
    for bar, v in zip(bars, vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    axes[2].set_ylim(0, max(vals) * 1.18)
    axes[2].set_ylabel("Share of Predicted Boxes (%)")
    axes[2].set_title(f"Challenge Scale Sensitivity ({ch['total_detections']:,} Total Boxes)")

    fig.suptitle("VisDrone2019-DET test-challenge (1,580 Images) Champion Prediction Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/visdrone"))
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    setup_style()
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    eda_json = Path("results/eda/dataset_stats.json")
    if eda_json.exists():
        plot_eda(eda_json, fig_dir / "01_visdrone_eda.png")

    plot_baseline_fitting("exp01_yolo11n_640_baseline", fig_dir / "02_baseline_loss_and_fitting.png")

    val_csv = Path("results/metrics/all_experiments_summary.csv")
    test_csv = Path("results/metrics/test_dev_summary.csv")
    val_cls_csv = Path("results/metrics/val_per_class_ap.csv")
    scale_csv = Path("results/metrics/scale_analysis.csv")

    if val_csv.exists() and test_csv.exists():
        val_df = pd.read_csv(val_csv)
        test_df = pd.read_csv(test_csv)

        iterative_exps = [
            ("exp01_yolo11n_640_baseline", "Baseline: YOLO11n (640)"),
            ("exp02_yolo11s_640_capacity", "Cycle 1: YOLO11s (640)"),
            ("exp03_yolo11s_960_resolution", "Cycle 2: YOLO11s (960)"),
            ("exp04_yolo11s_960_optimized", "Cycle 3: YOLO11s Opt (960)"),
            ("exp08_yolo26s_960_optimized", "Cycle 4: YOLO26s Opt (960)"),
        ]
        plot_iterative_loss_comparison(iterative_exps, fig_dir / "03_iterative_loss_comparison.png")
        plot_iterative_metrics(val_df, test_df, fig_dir / "04_iterative_metrics_progression.png")
        plot_multiversion(val_df, test_df, fig_dir / "07_multiversion_yolo_comparison.png")

        champ_exp = "exp04_yolo11s_960_optimized_infer1280"
        champ_weights_name = "exp04_yolo11s_960_optimized"
        champ_imgsz = 1280

        if val_cls_csv.exists():
            val_cls_df = pd.read_csv(val_cls_csv)
            selected = [
                "exp01_yolo11n_640_baseline",
                "exp02_yolo11s_640_capacity",
                "exp03_yolo11s_960_resolution",
                "exp04_yolo11s_960_optimized",
                "exp08_yolo26s_960_optimized",
                "exp04_yolo11s_960_optimized_infer1280",
            ]
            plot_per_class_ap(val_cls_df, selected, fig_dir / "05_per_class_ap_comparison.png")

        if scale_csv.exists():
            plot_scale_recall(pd.read_csv(scale_csv), fig_dir / "06_object_scale_recall_analysis.png")

        plot_confusion_comparison("exp01_yolo11n_640_baseline", champ_exp, fig_dir / "08_confusion_matrices_comparison.png")

        base_pt = Path("models/exp01_yolo11n_640_baseline.pt")
        champ_pt = Path("models") / f"{champ_weights_name}.pt"
        if base_pt.exists() and champ_pt.exists():
            plot_qualitative_val(base_pt, champ_pt, champ_imgsz, args.data_dir, fig_dir / "09_qualitative_val_comparison.png", args.device)

    challenge_json = Path("results/metrics/challenge_summary.json")
    if challenge_json.exists() and eda_json.exists():
        plot_challenge_distribution(challenge_json, eda_json, fig_dir / "11_test_challenge_distribution.png")

    print("All figures generated in results/figures/")


if __name__ == "__main__":
    main()
