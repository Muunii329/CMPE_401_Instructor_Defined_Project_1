# Design, Optimization, and Comparative Evaluation of Modern YOLO Models on VisDrone2019-DET

This repository contains the full experimental workflow, trained models, evaluation results, and analysis for CMPE 401 Project 1.

The main goal of this project is to build a reliable and reproducible object detection system for aerial images. It also explores how models learn during training, how to identify overfitting and underfitting, and how different improvements affect model performance. As part of the project, four generations of Ultralytics YOLO models (YOLOv8, YOLOv10, YOLO11, and YOLO26) are tested and compared using the VisDrone2019-DET dataset.

Detecting objects in drone footage is more challenging than working with regular ground-level datasets such as COCO. Objects are often very small, close together, partially hidden, and unevenly distributed across different categories. Some classes appear much more frequently than others, which makes detection more difficult.

The project started with a YOLO11n baseline trained at a resolution of 640x640, achieving `0.2804` validation mAP@50 and `0.2469` test-dev mAP@50.

Through several rounds of structured improvements, validation performance increased to `0.5096` mAP@50 and `0.3129` mAP@50:95. On the held-out `test-dev` dataset, the model achieved `0.4339` mAP@50 and `0.2576` mAP@50:95.

One of the biggest improvements was in detecting small objects. Recall for objects smaller than 32x32 pixels increased from `25.04%` to `53.45%`, more than doubling the original performance.

---

## Project Highlights

| Milestone | Model & Config | Val mAP@50 | Val mAP@50:95 | Test-Dev mAP@50 | Test-Dev mAP@50:95 | Small-Object Recall (Val) | GPU Infer FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Part I) | YOLO11n @ 640 | 0.2804 | 0.1583 | 0.2469 | 0.1367 | 25.04% | 454.1 |
| Cycle 1: Capacity | YOLO11s @ 640 | 0.3665 | 0.2140 | 0.3139 | 0.1791 | 33.57% | 237.6 |
| Cycle 2: Resolution | YOLO11s @ 960 | 0.4661 | 0.2856 | 0.3922 | 0.2306 | 46.40% | 110.6 |
| Cycle 3: Regularized + Cos LR | YOLO11s Opt @ 960 | 0.4620 | 0.2814 | 0.3948 | 0.2337 | 46.08% | 109.4 |
| Cycle 4: Modern Architecture | YOLO26s Opt @ 960 | 0.4675 | 0.2852 | 0.3992 | 0.2346 | 46.05% | 110.3 |
| Inference Scaling (YOLO11s) | YOLO11s Opt @ 1280 | 0.5064 | 0.3109 | **0.4339** | **0.2576** | **53.45%** | 70.2 |
| Inference Scaling (YOLO26s) | YOLO26s Opt @ 1280 | **0.5096** | **0.3129** | 0.4332 | 0.2558 | 52.97% | 66.5 |

All experiments were run on a single NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB of VRAM. The project used PyTorch 2.6.0 (CUDA 12.4) and Ultralytics 8.4.234. A fixed random seed of `42` and an effective batch size (`nbs`) of `64` were used across all experiments to keep the results consistent and reproducible.

---

## Repository Structure

```text
CMPE_401_Instructor_Defined_Project_1/
├── configs/
│   ├── visdrone.yaml                       Dataset split and 10-class mapping
│   └── experiments.yaml                    Central configuration for all 8 training runs
├── scripts/
│   ├── prepare_visdrone.py                 Converts raw VisDrone annotations to YOLO format
│   ├── eda_visdrone.py                     Computes split, scale, density, and class statistics
│   ├── run_experiments.py                  Reproducible multi-experiment training runner
│   ├── evaluate_models.py                  Evaluates val, test-dev, per-class AP, and scale recall
│   ├── infer_challenge.py                  Runs test-challenge inference and exports submission files
│   └── generate_plots.py                   Generates all analysis figures from saved CSV/JSON logs
├── models/                                 All 8 trained best.pt checkpoints (optimizer-stripped)
│   ├── exp01_yolo11n_640_baseline.pt
│   ├── exp02_yolo11s_640_capacity.pt
│   ├── exp03_yolo11s_960_resolution.pt
│   ├── exp04_yolo11s_960_optimized.pt
│   ├── exp05_yolov8s_640_compare.pt
│   ├── exp06_yolov10s_640_compare.pt
│   ├── exp07_yolo26s_640_compare.pt
│   └── exp08_yolo26s_960_optimized.pt
├── results/
│   ├── challenge/
│   │   └── visdrone_test_challenge_predictions.zip  Official 1,580-file test-challenge submission (conf=0.001)
│   ├── eda/dataset_stats.json
│   ├── metrics/
│   │   ├── all_experiments_summary.csv     Full validation metrics and latency benchmark
│   │   ├── test_dev_summary.csv            Full held-out test-dev metrics (1,610 images)
│   │   ├── val_per_class_ap.csv            Per-class AP@50 and AP@50:95 on val
│   │   ├── test_dev_per_class_ap.csv       Per-class AP@50 and AP@50:95 on test-dev
│   │   ├── scale_analysis.csv              Small, medium, and large object recall breakdown
│   │   ├── challenge_summary.json          test-challenge stats for YOLO11s Opt @ 1280
│   │   ├── challenge_summary_yolo26s.json  test-challenge stats for YOLO26s Opt @ 1280
│   │   ├── training_histories/             Per-epoch CSV logs for all 8 trained models
│   │   ├── run_meta/                       Wall-clock training times and hyperparameters
│   │   └── confusion_matrices/             Normalized confusion matrices across runs
│   └── figures/                            11 generated analysis and qualitative detection figures
├── requirements.txt
└── README.md
```

---

## Dataset Analysis (VisDrone2019-DET)

# Dataset and Exploratory Data Analysis

I use Task 1 (Object Detection in Images) from the [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) dataset. It contains 10 object classes: `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, and `motor`.

Ignored regions (class ID 0) and miscellaneous annotations (class ID 11) are removed during label conversion. The remaining class IDs, from 1 to 10, are converted to 0 through 9.

| Split | Images | Ground Truth Boxes | Avg Resolution | Mean Objects / Image | Max Objects / Image | Small (<32x32 px) | Medium (32x32 to 96x96 px) | Large (>96x96 px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 6,471 | 343,197 | 1520 x 1002 | 53.0 | 902 | 60.5% | 34.0% | 5.5% |
| `val` | 548 | 38,759 | 1291 x 726 | 70.7 | 317 | 68.6% | 28.7% | 2.8% |
| `test-dev` | 1,610 | 75,101 | 1442 x 856 | 46.6 | 461 | 67.7% | 29.1% | 3.2% |
| `test-challenge` | 1,580 | Unlabeled | 1432 x 887 | N/A | N/A | N/A | N/A | N/A |

![VisDrone2019-DET Exploratory Data Analysis](results/figures/01_visdrone_eda.png)

Three main characteristics of this dataset influenced my model design:

1. **Most objects are very small.** More than 60% of training objects and nearly 69% of validation objects have an area smaller than 1,024 square pixels (less than 32x32 pixels). The median training box area is only 680 square pixels (roughly 26x26 pixels). When a 1520x1002 image is resized to 640x640, a 24x24 pixel pedestrian becomes roughly 10x10 pixels. At this size, it barely covers a single cell on the stride-8 `P3` detection head.

2. **The classes are heavily imbalanced.** Cars make up 144,864 training instances (42.2%), while pedestrians account for 79,337 (23.1%). In comparison, `awning-tricycle` has only 3,246 instances (0.95%) and `tricycle` has 4,812 (1.40%). This creates a 44.6x difference between the most and least common classes.

3. **Images are crowded and the data distribution differs between splits.** Some training images contain as many as 902 objects. The validation images are even more crowded and contain smaller objects on average, with 70.7 objects per image and 68.6% small objects, compared to 53.0 objects per image and 60.5% small objects in training. To avoid missing detections in these crowded images, Ultralytics automatically increases `max_det` beyond its default limit of 300.

---

## Part I: Baseline Model

For the baseline experiment (`exp01_yolo11n_640_baseline`), I fine-tuned a COCO-pretrained **YOLO11n** model. It has 2.607M parameters, 6.58 GFLOPs, and a weight file size of 5.23 MB.

The model was trained at the standard `640x640` resolution for 20 epochs using `batch=16`, `nbs=64`, and `seed=42`. Default Mosaic augmentation was used (`mosaic=1.0`, `close_mosaic=5`), along with Ultralytics `optimizer=auto`. This automatically selected AdamW with `lr=0.000714`, `momentum=0.9`, `weight_decay=0.0005`, and linear learning rate decay.

| Split | Precision | Recall | F1 Score | mAP@50 | mAP@75 | mAP@50:95 | GPU Inference (ms) | GPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (548 imgs) | 0.4141 | 0.3041 | 0.3507 | 0.2804 | 0.1561 | 0.1583 | 2.20 | 454.1 |
| Test-Dev (1,610 imgs) | 0.3715 | 0.2791 | 0.3187 | 0.2469 | 0.1357 | 0.1367 | 1.84 | 542.1 |

Looking at individual class results, the baseline performs much better on large and common vehicles than on smaller or less common categories.

For example, `car` achieves an AP@50 of `0.7027`, followed by `bus` at `0.3815` and `van` at `0.3197`. However, performance is much lower for `bicycle` (`0.0549`), `awning-tricycle` (`0.0894`), `tricycle` (`0.1754`), and `people` (`0.2137`).

The difference is also clear when looking at object sizes. Recall reaches `86.05%` for large objects and `66.60%` for medium objects, but drops to only `25.04%` for the 26,586 small objects in the validation set.

---

## Part II: Loss Curve and Fitting Analysis

![YOLO11n Baseline Loss and Fitting Analysis](results/figures/02_baseline_loss_and_fitting.png)

I examined the training and validation curves of `exp01_yolo11n_640_baseline` to understand how the model learned over the 20 epochs. The results show three main stages:

- **Warmup and early learning (Epochs 1 to 3):** Classification loss drops quickly from `1.979` to `1.371` on training data and from `1.410` to `1.333` on validation data. During this stage, the pretrained COCO classification head adjusts to the 10 VisDrone classes. Validation mAP@50 also increases from `0.168` to `0.210`.

- **Training with Mosaic augmentation (Epochs 4 to 15):** Both training and validation losses decrease steadily. Interestingly, validation total loss stays below training total loss during this period. At epoch 15, training total loss is `3.647`, while validation total loss is `3.583`, resulting in a generalization gap of `-0.064`. This happens because Mosaic combines four training images into one, creating more crowded and difficult scenes than the normal validation images.

- **Fine-tuning after Mosaic is turned off (Epochs 16 to 20):** When Mosaic augmentation stops at epoch 16, training box loss drops from `1.608` to `1.545` and eventually reaches `1.504` at epoch 20. Training classification loss also decreases from `1.136` to `1.039`. Validation losses improve more slowly, with box loss changing from `1.547` to `1.530` and classification loss from `1.136` to `1.106`. As a result, the total loss gap changes from `-0.064` at epoch 15 to `+0.092` at epoch 20.

### Diagnosing Underfitting vs Overfitting

1. **Main issue: Underfitting caused by model size and input resolution.** Even after 20 epochs, training and validation box losses remain relatively high at `1.504` and `1.530`. Validation recall also stops improving significantly at `30.41%`. YOLO11n has only `2.607M` parameters and a width multiplier of `0.25`, which limits its ability to distinguish between visually similar categories in crowded aerial images. Examples include `pedestrian` vs `people`, `tricycle` vs `awning-tricycle`, and `van` vs `car`. Resizing 1520x1002 images to 640x640 also removes a lot of detail from small objects before the model even begins processing them.

2. **Secondary issue: Some overfitting after Mosaic is disabled.** The training set contains 6,471 images, while the validation set contains only 548. The validation set also has a higher percentage of small objects (`68.6%` compared to `60.5%`). Once Mosaic is turned off, the model starts fitting the cleaner training images more closely, while validation performance improves more slowly. This suggests mild late-stage overfitting. The effect is still relatively small with YOLO11n, but it could become more noticeable with larger models.

---

## Parts III & IV: Controlled Experiments and Model Improvements

I ran several experiments to improve the baseline model. Each experiment changed a specific set of settings based on the problems identified during the earlier analysis.

To make the comparisons fair, I kept the dataset split, random seed (`42`), training duration (`20` epochs), `close_mosaic=5`, and effective batch size (`nbs=64`) consistent across the experiments.

![Iterative Loss Comparison](results/figures/03_iterative_loss_comparison.png)

![Iterative Metrics Progression](results/figures/04_iterative_metrics_progression.png)

### Cycle 1: Increasing Model Capacity (`exp01` -> `exp02_yolo11s_640_capacity`)

- **Baseline:** `exp01_yolo11n_640_baseline` (2.607M parameters, 640x640 resolution, validation mAP@50 = `0.2804`, validation mAP@50:95 = `0.1583`).
- **Experimental Settings:** Same dataset, 640x640 resolution, `batch=16`, `nbs=64`, 20 epochs, `AdamW(lr=0.000714)`, identical augmentation, and `seed=42`.
- **Modification:** I increased the model width multiplier from `0.25` (`yolo11n`, 2.607M parameters, 6.58 GFLOPs) to `0.50` (`yolo11s`, 9.432M parameters, 21.69 GFLOPs). This increased model capacity by 3.62x to address the underfitting observed in the baseline.

**Evaluation:**

| Metric | Baseline (`yolo11n` @ 640) | Cycle 1 (`yolo11s` @ 640) | Absolute Delta |
| :--- | :---: | :---: | :---: |
| Val mAP@50 | 0.2804 | 0.3665 | +0.0861 |
| Val mAP@50:95 | 0.1583 | 0.2140 | +0.0557 |
| Test-Dev mAP@50 | 0.2469 | 0.3139 | +0.0670 |
| Test-Dev mAP@50:95 | 0.1367 | 0.1791 | +0.0424 |
| Val Small-Object Recall | 25.04% | 33.57% | +8.53 pp |
| Epoch 20 Train / Val Cls Loss | 1.039 / 1.106 | 0.872 / 0.954 | -0.167 / -0.152 |

**Analysis:** Increasing the model size reduced both training and validation losses throughout the experiment. Precision improved from `0.4141` to `0.4833`, while recall increased from `0.3041` to `0.3765`.

Some of the less common classes also improved significantly. For example, `bicycle` AP@50 more than doubled from `0.0549` to `0.1223`, while `bus` increased from `0.3815` to `0.5230`.

As expected from bias-variance theory, the larger model fitted the training data more closely. The final classification loss gap increased slightly from `+0.067` to `+0.082`.

**Conclusion:** Increasing the model from nano to small helped address the capacity limitations of the baseline. Validation mAP@50:95 improved by `+0.0557`, while GPU inference speed remained at `237.6 FPS`. However, small-object recall was still only `33.57%`, suggesting that the 640px input resolution was the next major limitation.

---

### Cycle 2: Increasing Input Resolution (`exp02` -> `exp03_yolo11s_960_resolution`)

- **Baseline:** `exp02_yolo11s_640_capacity` (validation mAP@50 = `0.3665`, validation mAP@50:95 = `0.2140`, test-dev mAP@50:95 = `0.1791`).
- **Experimental Settings:** Same `yolo11s` weights, 20 epochs, `AdamW(lr=0.000714)`, identical augmentation, `nbs=64`, and `seed=42`. The physical batch size was reduced to `8` to fit within the GPU's 8 GB VRAM while maintaining the same effective gradient accumulation batch size of 64.
- **Modification:** I increased the input resolution from `640x640` to `960x960`. This provides 2.25x more pixels per image and increases the stride-8 `P3` detection grid from `80x80` to `120x120`.

**Evaluation:**

| Metric | Cycle 1 (`yolo11s` @ 640) | Cycle 2 (`yolo11s` @ 960) | Absolute Delta |
| :--- | :---: | :---: | :---: |
| Val mAP@50 | 0.3665 | 0.4661 | +0.0996 |
| Val mAP@50:95 | 0.2140 | 0.2856 | +0.0716 |
| Test-Dev mAP@50 | 0.3139 | 0.3922 | +0.0783 |
| Test-Dev mAP@50:95 | 0.1791 | 0.2306 | +0.0515 |
| Val Small-Object Recall | 33.57% | 46.40% | +12.83 pp |
| Epoch 20 Train / Val Box Loss | 1.343 / 1.377 | 1.253 / 1.267 | -0.090 / -0.110 |

**Analysis:** Increasing the resolution produced the largest single improvement in the entire study. Keeping 2.25x more pixel information helped the `P3` feature level detect distant pedestrians, bicycles, and motorcycles that were difficult to distinguish at 640px.

Some individual classes improved considerably:

- `pedestrian` AP@50 increased from `0.3973` to `0.5446` (`+14.7 pp`).
- `bicycle` increased from `0.1223` to `0.2361` (`+11.4 pp`).
- `motor` increased from `0.4121` to `0.5539` (`+14.2 pp`).

Small-object recall also increased by `+12.83 pp` in a single experiment.

The trade-off was increased inference time. GPU latency went from `4.21 ms` to `9.04 ms`, but the model still achieved `110.6 FPS` on GPU and `89.7 FPS` end-to-end.

**Conclusion:** Increasing input resolution had a greater impact than simply increasing model size. This confirmed my earlier observation that preserving image details is especially important for detecting small objects in aerial images.

---

### Cycle 3: Regularization, Minority-Class Augmentation, and Cosine Learning Rate (`exp03` -> `exp04_yolo11s_960_optimized`)

- **Baseline:** `exp03_yolo11s_960_resolution` (validation mAP@50:95 = `0.2856`, test-dev mAP@50:95 = `0.2306`, epoch-20 classification loss gap = `+0.072`).
- **Experimental Settings:** Same `yolo11s` architecture, `960x960` resolution, `batch=8`, `nbs=64`, 20 epochs, and `seed=42`.
- **Modification:** I introduced several changes to reduce overfitting and help the model handle the 44.6x class imbalance:
  - Explicit `AdamW` with `lr0=0.0008` and **cosine learning rate scheduling** (`cos_lr=True`, `warmup_epochs=4.0`) to allow smoother adjustments toward the end of training.
  - Increased **L2 weight decay** from `0.0005` to `0.0008` to reduce overfitting after Mosaic augmentation is disabled.
  - Added **Copy-Paste (`0.15`) and MixUp (`0.10`)**, along with stronger scale augmentation (`0.50` to `0.65`). These changes expose the model to more object sizes and different contexts, including less common classes.

**Evaluation:**

| Metric | Cycle 2 (`yolo11
- **Validation vs held-out generalization can diverge under heavy regularization.** Cycle 3 looked slightly worse on the 548-image validation split at 20 epochs, yet cut the classification generalization gap by 39% and won the 1,610-image held-out `test-dev` split at both 960px and 1280px. Evaluating on a separate held-out test split prevented throwing away our best-generalizing recipe.
- **Future directions:** Adding a stride-4 `P2` detection head (such as `yolo26-p2`), extending training from 20 to 80+ epochs so Cycle 3's heavier regularization fully converges, and applying tiled sliced inference (SAHI) on 1920x1080 frames would push small-object recall and rare-class AP (`bicycle`, `awning-tricycle`) even higher.
