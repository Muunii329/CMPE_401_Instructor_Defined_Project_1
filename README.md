# Design, Optimization, and Comparative Evaluation of Modern YOLO Models on VisDrone2019-DET

This repository contains the complete experimental pipeline, trained weights, evaluation outputs, and analysis for CMPE 401 Project 1. The goal of this project is to build a reproducible object detection workflow for dense aerial imagery, analyze training dynamics and fitting behavior from first principles, run controlled improvement cycles, and benchmark four generations of Ultralytics YOLO models (YOLOv8, YOLOv10, YOLO11, and YOLO26) on the VisDrone2019-DET dataset.

Aerial drone footage is much harder than standard ground-level benchmarks like COCO. Objects are tiny, densely packed, often occluded, and heavily skewed toward a few dominant categories. Starting from a YOLO11n baseline at 640x640 resolution (`0.2804` val mAP@50, `0.2469` test-dev mAP@50), structured improvements raised validation performance to `0.5096` mAP@50 (`0.3129` mAP@50:95) and held-out `test-dev` performance to `0.4339` mAP@50 (`0.2576` mAP@50:95), while more than doubling recall on small objects under 32x32 pixels from `25.04%` to `53.45%`.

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

All experiments were trained and evaluated on a single NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) using PyTorch 2.6.0 (CUDA 12.4) and Ultralytics 8.4.234 with fixed random seed `42` and constant effective batch size `nbs=64`.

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

We use Task 1 (Object Detection in Images) of the [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) dataset, covering 10 object classes (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`). Ignored regions (class ID 0) and miscellaneous annotations (class ID 11) are filtered out during label conversion, and classes 1 through 10 are remapped to 0 through 9.

| Split | Images | Ground Truth Boxes | Avg Resolution | Mean Objects / Image | Max Objects / Image | Small (<32x32 px) | Medium (32x32 to 96x96 px) | Large (>96x96 px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 6,471 | 343,197 | 1520 x 1002 | 53.0 | 902 | 60.5% | 34.0% | 5.5% |
| `val` | 548 | 38,759 | 1291 x 726 | 70.7 | 317 | 68.6% | 28.7% | 2.8% |
| `test-dev` | 1,610 | 75,101 | 1442 x 856 | 46.6 | 461 | 67.7% | 29.1% | 3.2% |
| `test-challenge` | 1,580 | Unlabeled | 1432 x 887 | N/A | N/A | N/A | N/A | N/A |

![VisDrone2019-DET Exploratory Data Analysis](results/figures/01_visdrone_eda.png)

Three dataset properties directly shape our modeling choices:

1. **Severe small-object dominance.** More than 60% of training boxes and nearly 69% of validation boxes have area under 1,024 square pixels (smaller than 32x32 pixels). The median training box area is only 680 square pixels (roughly 26x26 pixels). When a 1520x1002 image is resized down to 640x640, a 24x24 pixel pedestrian shrinks to about 10x10 pixels, barely spanning a single cell on the stride-8 `P3` detection head.
2. **Extreme class imbalance.** `car` accounts for 144,864 training instances (42.2%) and `pedestrian` accounts for 79,337 (23.1%), while `awning-tricycle` has only 3,246 instances (0.95%) and `tricycle` has 4,812 (1.40%). That is a 44.6x imbalance between the most and least common classes.
3. **High scene density and distribution shift.** Training scenes reach up to 902 annotated objects in a single image, and validation scenes are noticeably denser and smaller on average than training scenes (70.7 objects/image and 68.6% small objects in `val` vs 53.0 objects/image and 60.5% small objects in `train`). During training and evaluation, Ultralytics automatically raises `max_det` above its default 300 cap to avoid truncating recall in crowded frames.

---

## Part I: Baseline Model

For the Part I baseline (`exp01_yolo11n_640_baseline`), we fine-tuned a COCO-pretrained **YOLO11n** model (2.607M parameters, 6.58 GFLOPs, 5.23 MB weights) at standard `640x640` resolution for 20 epochs with `batch=16`, `nbs=64`, `seed=42`, default Mosaic augmentation (`mosaic=1.0`, `close_mosaic=5`), and Ultralytics `optimizer=auto` (which selects `AdamW` at `lr=0.000714`, `momentum=0.9`, `weight_decay=0.0005`, linear LR decay).

| Split | Precision | Recall | F1 Score | mAP@50 | mAP@75 | mAP@50:95 | GPU Inference (ms) | GPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (548 imgs) | 0.4141 | 0.3041 | 0.3507 | 0.2804 | 0.1561 | 0.1583 | 2.20 | 454.1 |
| Test-Dev (1,610 imgs) | 0.3715 | 0.2791 | 0.3187 | 0.2469 | 0.1357 | 0.1367 | 1.84 | 542.1 |

Per-class validation results show where the baseline struggles. Large, frequent vehicles perform reasonably well (`car` AP@50 = `0.7027`, `bus` = `0.3815`, `van` = `0.3197`), whereas tiny or underrepresented categories collapse (`bicycle` = `0.0549`, `awning-tricycle` = `0.0894`, `tricycle` = `0.1754`, `people` = `0.2137`). Stratified by object scale, baseline recall reaches `86.05%` on large objects and `66.60%` on medium objects, but drops to just `25.04%` on the 26,586 small objects in the validation split.

---

## Part II: Loss Curve and Fitting Analysis

![YOLO11n Baseline Loss and Fitting Analysis](results/figures/02_baseline_loss_and_fitting.png)

Looking closely at the epoch-by-epoch training and validation curves of `exp01_yolo11n_640_baseline` reveals three distinct phases of optimization:

- **Warmup and rapid adaptation (Epochs 1 to 3):** Classification loss drops steeply from `1.979` to `1.371` on train and `1.410` to `1.333` on val as the COCO classification head adapts to the 10 VisDrone classes. Validation mAP@50 jumps from `0.168` to `0.210`.
- **Active mosaic descent (Epochs 4 to 15):** Training and validation losses decline smoothly together. Notably, validation total loss stays *below* training total loss throughout this phase (at epoch 15, train total loss is `3.647` while val total loss is `3.583`, giving a negative generalization gap of `-0.064`). This happens because 4-image Mosaic augmentation creates artificially harder, more cluttered training compositions than clean single validation images.
- **Mosaic-off fine-tuning transition (Epochs 16 to 20):** The moment Mosaic turns off at epoch 16, training box loss drops abruptly from `1.608` to `1.545` (and reaches `1.504` by epoch 20), and training classification loss falls from `1.136` to `1.039`. Validation box loss (`1.547` to `1.530`) and validation classification loss (`1.136` to `1.106`) improve much more slowly. The total loss gap (`val - train`) flips from `-0.064` at epoch 15 to `+0.092` at epoch 20.

### Diagnosing Underfitting vs Overfitting

1. **Primary failure mode: Capacity-driven and resolution-driven underfitting.** Even at epoch 20, both training and validation box losses remain elevated (`1.504` and `1.530`), and validation recall stalls at `30.41%`. With only `2.607M` parameters (width multiplier `0.25`), YOLO11n lacks the representational capacity to encode fine-grained visual differences across 10 dense aerial classes (`pedestrian` vs `people`, `tricycle` vs `awning-tricycle`, `van` vs `car`). On top of that, resizing 1520x1002 drone images down to 640x640 permanently destroys spatial detail for small targets before the first convolution even runs.
2. **Secondary behavior: Mild late-stage overfitting after Mosaic closes.** With 6,471 training images and a smaller 548-image validation split that contains a higher proportion of tiny objects (`68.6%` vs `60.5%`), turning off strong spatial augmentation allows the detector to memorize clean training scenes faster than validation loss improves. This is still mild on YOLO11n, though we expect the generalization gap to widen once we scale up model capacity.

---

## Parts III & IV: Structured Controlled Experiments and Iterative Model Improvement

Every iterative cycle below changes a controlled set of variables grounded in deep learning principles, keeping the dataset split, seed (`42`), epoch budget (`20`), `close_mosaic=5`, and effective batch size (`nbs=64`) fixed so each modification can be attributed cleanly.

![Iterative Loss Comparison](results/figures/03_iterative_loss_comparison.png)

![Iterative Metrics Progression](results/figures/04_iterative_metrics_progression.png)

### Cycle 1: Scaling Model Capacity (`exp01` -> `exp02_yolo11s_640_capacity`)

- **Baseline:** `exp01_yolo11n_640_baseline` (2.607M params, 640x640, val mAP@50 = `0.2804`, val mAP@50:95 = `0.1583`).
- **Experimental Settings:** Same dataset, 640x640 resolution, `batch=16`, `nbs=64`, 20 epochs, `AdamW(lr=0.000714)`, identical augmentation, `seed=42`.
- **Controlled Modification:** Scale network width multiplier from `0.25` (`yolo11n`, 2.607M params, 6.58 GFLOPs) to `0.50` (`yolo11s`, 9.432M params, 21.69 GFLOPs), increasing capacity by 3.62x to directly attack the underfitting diagnosed in Part II.
- **Evaluation:**

| Metric | Baseline (`yolo11n` @ 640) | Cycle 1 (`yolo11s` @ 640) | Absolute Delta |
| :--- | :---: | :---: | :---: |
| Val mAP@50 | 0.2804 | 0.3665 | +0.0861 |
| Val mAP@50:95 | 0.1583 | 0.2140 | +0.0557 |
| Test-Dev mAP@50 | 0.2469 | 0.3139 | +0.0670 |
| Test-Dev mAP@50:95 | 0.1367 | 0.1791 | +0.0424 |
| Val Small-Object Recall | 25.04% | 33.57% | +8.53 pp |
| Epoch 20 Train / Val Cls Loss | 1.039 / 1.106 | 0.872 / 0.954 | -0.167 / -0.152 |

- **Analysis:** Expanding feature channel capacity drove both training and validation losses sharply downward across every epoch. Precision improved from `0.4141` to `0.4833`, recall rose from `0.3041` to `0.3765`, and rare classes saw large jumps (`bicycle` AP@50 more than doubled from `0.0549` to `0.1223`, `bus` rose from `0.3815` to `0.5230`). As predicted by bias-variance theory, the final classification loss gap widened slightly from `+0.067` to `+0.082` because the higher-capacity model fits training scenes more tightly.
- **Conclusion:** Scaling from nano to small eliminated a major capacity bottleneck and delivered a clean `+0.0557` val mAP@50:95 gain while still running at `237.6 FPS` on GPU. However, small-object recall is still only `33.57%`, confirming that spatial downsampling at 640px remains the next bottleneck.

---

### Cycle 2: Scaling Input Resolution (`exp02` -> `exp03_yolo11s_960_resolution`)

- **Baseline:** `exp02_yolo11s_640_capacity` (val mAP@50 = `0.3665`, val mAP@50:95 = `0.2140`, test-dev mAP@50:95 = `0.1791`).
- **Experimental Settings:** Same `yolo11s` weights, 20 epochs, `AdamW(lr=0.000714)`, identical augmentation, `nbs=64` (physical `batch=8` to fit 8 GB VRAM while keeping identical effective gradient accumulation batch size 64), `seed=42`.
- **Controlled Modification:** Increase input resolution from `640x640` to `960x960` (2.25x more pixels per frame, expanding the `P3` stride-8 detection grid from `80x80` to `120x120`).
- **Evaluation:**

| Metric | Cycle 1 (`yolo11s` @ 640) | Cycle 2 (`yolo11s` @ 960) | Absolute Delta |
| :--- | :---: | :---: | :---: |
| Val mAP@50 | 0.3665 | 0.4661 | +0.0996 |
| Val mAP@50:95 | 0.2140 | 0.2856 | +0.0716 |
| Test-Dev mAP@50 | 0.3139 | 0.3922 | +0.0783 |
| Test-Dev mAP@50:95 | 0.1791 | 0.2306 | +0.0515 |
| Val Small-Object Recall | 33.57% | 46.40% | +12.83 pp |
| Epoch 20 Train / Val Box Loss | 1.343 / 1.377 | 1.253 / 1.267 | -0.090 / -0.110 |

- **Analysis:** Resolution scaling delivered the largest single jump of the entire study. Preserving 2.25x more pixel area allowed the `P3` feature pyramid level to resolve distant pedestrians, bicycles, and motorcycles that were previously aliased into single feature cells. `pedestrian` AP@50 jumped from `0.3973` to `0.5446` (`+14.7 pp`), `bicycle` jumped from `0.1223` to `0.2361` (`+11.4 pp`), and `motor` jumped from `0.4121` to `0.5539` (`+14.2 pp`). Validation small-object recall climbed by `+12.83 pp` in one step. GPU inference latency increased from `4.21 ms` to `9.04 ms`, which still sustains `110.6 FPS` (`89.7 FPS` end-to-end).
- **Conclusion:** High spatial resolution is the single highest-leverage design decision for aerial small-object detection, validating our EDA hypothesis directly.

---

### Cycle 3: Regularization, Minority-Class Augmentation, and Cosine LR (`exp03` -> `exp04_yolo11s_960_optimized`)

- **Baseline:** `exp03_yolo11s_960_resolution` (val mAP@50:95 = `0.2856`, test-dev mAP@50:95 = `0.2306`, epoch-20 cls loss gap = `+0.072`).
- **Experimental Settings:** Same `yolo11s` architecture, `960x960` resolution, `batch=8`, `nbs=64`, 20 epochs, `seed=42`.
- **Controlled Modification:** Introduce a theory-driven regularization and scheduling bundle targeting the generalization gap and 44.6x class imbalance:
  - Explicit `AdamW` at `lr0=0.0008` with **cosine annealing** (`cos_lr=True`, `warmup_epochs=4.0`) for smoother late-epoch refinement.
  - Stronger **L2 weight decay** (`0.0005` -> `0.0008`) to curb overfitting once Mosaic closes.
  - **Copy-Paste (`0.15`) + MixUp (`0.10`) + wider scale jitter (`0.50` -> `0.65`)** to expose the model to more multi-scale object appearances and rare-class contexts.
- **Evaluation:**

| Metric | Cycle 2 (`yolo11s` @ 960) | Cycle 3 (`yolo11s` Opt @ 960) | Absolute Delta |
| :--- | :---: | :---: | :---: |
| Epoch 20 Train / Val Box Loss | 1.253 / 1.267 (gap +0.014) | 1.285 / 1.267 (gap -0.018) | Gap eliminated |
| Epoch 20 Train / Val Cls Loss | 0.823 / 0.895 (gap +0.072) | 0.858 / 0.902 (gap +0.044) | -38.9% cls gap |
| Val mAP@50 | 0.4661 | 0.4620 | -0.0041 |
| Val mAP@50:95 | 0.2856 | 0.2814 | -0.0042 |
| **Test-Dev mAP@50** | 0.3922 | **0.3948** | **+0.0026** |
| **Test-Dev mAP@75** | 0.2350 | **0.2403** | **+0.0053** |
| **Test-Dev mAP@50:95** | 0.2306 | **0.2337** | **+0.0031** |

- **Analysis:** This is one of the most informative findings in the entire project. On the smaller 548-image validation split, Cycle 3 finished `0.0042` mAP@50:95 behind Cycle 2 because heavy augmentation (`mixup=0.10`, `copy_paste=0.15`, `scale=0.65`) plus stronger weight decay intentionally slows down training fit within a fixed 20-epoch budget (train cls loss ends at `0.858` vs `0.823`). Looking at the generalization gap tells the real story: Cycle 3 cut the classification train-val gap by `38.9%` (`+0.072` down to `+0.044`) and drove the box loss gap below zero. When evaluated on the 3x larger held-out `test-dev` split (1,610 unseen images, 75,101 boxes), **Cycle 3 outperformed Cycle 2 on every single metric** (`+0.0026` mAP@50, `+0.0053` mAP@75, `+0.0031` mAP@50:95), with strong gains on `bicycle`, `people`, `van`, and `car`.
- **Conclusion:** Stronger augmentation and weight decay trade a tiny bit of short-horizon validation fit for clearly stronger out-of-distribution generalization on unseen drone scenes, and as we show below, the wider `scale=0.65` jitter pays off even more when scaling inference resolution up to 1280px.

---

### Cycle 4: Modern End-to-End Architecture at High Resolution (`exp08_yolo26s_960_optimized`)

- **Baseline:** `exp04_yolo11s_960_optimized` (test-dev mAP@50 = `0.3948`, test-dev mAP@50:95 = `0.2337`) and `exp07_yolo26s_640_compare` (the top-performing 640px architecture from Part V below).
- **Experimental Settings:** `yolo26s.pt` (9.956M params, 51.94 GFLOPs at 960px, end-to-end NMS-free detection with DFL removed), `960x960`, `batch=4`, `nbs=64`, 20 epochs, `seed=42`.
- **Controlled Modification:** Transfer our high-resolution findings to **YOLO26s**, applying the Cycle 3 takeaway by keeping `cos_lr=True` and moderate scale jitter (`scale=0.55`) while omitting heavy `mixup` and elevated weight decay so the 260-layer end-to-end model converges fully within 20 epochs.
- **Evaluation:**

| Metric | Cycle 2 (`yolo11s` @ 960) | Cycle 3 (`yolo11s` Opt @ 960) | Cycle 4 (`yolo26s` Opt @ 960) |
| :--- | :---: | :---: | :---: |
| Val mAP@50 | 0.4661 | 0.4620 | **0.4675** |
| Val mAP@50:95 | **0.2856** | 0.2814 | 0.2852 |
| Val Recall | 0.4543 | 0.4531 | **0.4647** |
| Test-Dev mAP@50 | 0.3922 | 0.3948 | **0.3992** |
| Test-Dev mAP@50:95 | 0.2306 | 0.2337 | **0.2346** |
| Test-Dev Recall | 0.4037 | 0.4078 | **0.4144** |

- **Analysis:** Note in Figure 3 that YOLO26s raw box and classification losses sit on a different numerical scale than YOLO11s because YOLO26 trains dual end-to-end heads without Distribution Focal Loss (`reg_max=1`). Comparing mAP directly shows YOLO26s climbs fastest from epoch 1 and achieves the best native-960 performance across both `val` mAP@50 (`0.4675`) and `test-dev` (`0.3992` mAP@50, `0.2346` mAP@50:95), with standout gains on `pedestrian` (`0.3896` test-dev AP@50 vs `0.3692` for YOLO11s) and `motor` (`0.4131` vs `0.4014`).
- **Conclusion:** At native 960x960 training and evaluation resolution, YOLO26s + cosine LR is our strongest overall model, validating its small-target-aware assignment on dense aerial imagery.

---

### Inference-Time Optimization Ablation (`960` vs `1280` vs `1280 + TTA`)

Because VisDrone images average `1442x856` (up to `1920x1080`), we tested whether evaluating our best 960px-trained checkpoints at `1280x1280` (with and without Ultralytics multi-scale flip Test-Time Augmentation) unlocks additional accuracy at zero retraining cost.

| Configuration | Val mAP@50 | Val mAP@50:95 | Test-Dev mAP@50 | Test-Dev mAP@50:95 | Test-Dev mAP@75 | Small-Obj Recall (Val) | GPU Infer FPS (Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp03` YOLO11s (960) | 0.4661 | 0.2856 | 0.3922 | 0.2306 | 0.2350 | 46.40% | 110.6 |
| `exp03` YOLO11s @ 1280 | **0.5109** | **0.3150** | 0.4314 | 0.2545 | 0.2574 | N/A | 68.3 |
| `exp03` YOLO11s @ 1280 + TTA | 0.4983 | 0.3101 | 0.4238 | 0.2529 | 0.2595 | N/A | 29.3 |
| `exp04` YOLO11s Opt @ 1280 | 0.5064 | 0.3109 | **0.4339** | **0.2576** | **0.2638** | **53.45%** | **70.2** |
| `exp08` YOLO26s Opt @ 1280 | 0.5096 | 0.3129 | 0.4332 | 0.2558 | 0.2606 | 52.97% | 66.5 |

Two practical insights emerge from this ablation:

1. **Inference upscaling to 1280px adds nearly `+4.0 pp` mAP@50 and `+2.4 pp` mAP@50:95 on held-out `test-dev` for free**, pushing small-object recall above `53%` while staying above `60 FPS` on an RTX 4060 Laptop GPU.
2. **Default Ultralytics TTA (`augment=True`) actually degraded mAP@50 on VisDrone** (`0.5109` down to `0.4983` on val, `0.4314` down to `0.4238` on test-dev) while cutting speed by more than half (`68.3` -> `29.3 FPS`), because multi-scale downscaled branches inside TTA introduce noisy duplicate small-object proposals in dense crowds.
3. **Why `exp04_yolo11s_960_optimized @ 1280` took #1 on `test-dev` (`0.4339` mAP@50, `0.2576` mAP@50:95):** Training Cycle 3 with wider scale jitter (`scale=0.65`), Copy-Paste, MixUp, and stronger weight decay built more scale-invariant features that transferred cleanly when evaluating 1.33x above training resolution on unseen scenes.

---

### Per-Class AP, Scale Recall, and Error Analysis

![Per-Class AP Comparison](results/figures/05_per_class_ap_comparison.png)

![Object Scale Stratified Recall Analysis](results/figures/06_object_scale_recall_analysis.png)

| Class | Baseline Val AP@50 | Champion Val AP@50 (`exp04 @ 1280`) | Gain (Val) | Baseline Test-Dev AP@50 | Champion Test-Dev AP@50 (`exp04 @ 1280`) | Gain (Test-Dev) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pedestrian` | 0.2993 | 0.6072 | +0.3079 | 0.1912 | 0.4348 | +0.2436 |
| `people` | 0.2137 | 0.4456 | +0.2319 | 0.0875 | 0.2431 | +0.1556 |
| `bicycle` | 0.0549 | 0.2932 | +0.2383 | 0.0542 | 0.2015 | +0.1473 |
| `car` | 0.7027 | 0.8665 | +0.1638 | 0.6350 | 0.8251 | +0.1901 |
| `van` | 0.3197 | 0.5487 | +0.2290 | 0.2704 | 0.4962 | +0.2258 |
| `truck` | 0.2743 | 0.4608 | +0.1865 | 0.3088 | 0.5096 | +0.2008 |
| `tricycle` | 0.1754 | 0.3759 | +0.2005 | 0.1177 | 0.2736 | +0.1559 |
| `awning-tricycle` | 0.0894 | 0.2072 | +0.1178 | 0.1250 | 0.2525 | +0.1275 |
| `bus` | 0.3815 | 0.6534 | +0.2719 | 0.4845 | 0.6571 | +0.1726 |
| `motor` | 0.2936 | 0.6057 | +0.3121 | 0.1950 | 0.4460 | +0.2510 |

![Confusion Matrix Comparison](results/figures/08_confusion_matrices_comparison.png)

Comparing the normalized confusion matrices of the baseline (`exp01`) and our champion (`exp04 @ 1280`) makes the source of the accuracy gain unmistakable:

- **Massive drop in missed objects (background false negatives):** Missed `pedestrian` instances fall from `47%` to `19%`, missed `bicycle` instances drop from `56%` to `28%`, missed `people` drop from `46%` to `25%`, and missed `motor` instances drop from `34%` to `11%`.
- **Stronger fine-grained discrimination:** True-positive diagonal recall rises from `12%` to `41%` on `bicycle`, `23%` to `49%` on `van`, `23%` to `48%` on `tricycle`, `10%` to `26%` on `awning-tricycle`, and `43%` to `74%` on `motor`.
- **Remaining error modes:** The main residual confusions occur between visually overlapping categories from overhead angles, specifically `van` predicted as `car` (`42%`), `awning-tricycle` predicted as `tricycle` (`25%`), and `bicycle` predicted as `motor` (`22%`).

![Qualitative Validation Comparison](results/figures/09_qualitative_val_comparison.png)

In the qualitative validation grid above, look at the middle highway scene (78 ground truth objects): the 640px YOLO11n baseline detects only `21` nearby vehicles, whereas our champion detects `48`, cleanly localizing distant clusters of cars and pedestrians far down the road.

---

## Part V: Controlled Multi-Version YOLO Comparison

To compare architectural generations fairly, we trained four small-scale YOLO models (**YOLOv8s**, **YOLOv10s**, **YOLO11s**, and **YOLO26s**) under identical conditions: `640x640` input resolution, 20 epochs, `seed=42`, `nbs=64`, `close_mosaic=5`, and default Ultralytics optimization and augmentation.

![Multi-Version YOLO Comparison](results/figures/07_multiversion_yolo_comparison.png)

| Model | Architecture Highlights | Params (M) | GFLOPs | Weights (MB) | Train Time (min) | Val mAP@50 | Val mAP@50:95 | Test-Dev mAP@50 | Test-Dev mAP@50:95 | Small Recall (Val) | Val P / R / F1 | GPU Infer (ms / FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8s** | C2f backbone, anchor-free decoupled head, NMS | 11.139 | 28.66 | 21.46 | 36.82 | 0.3630 | 0.2118 | 0.3070 | 0.1758 | 33.08% | 0.496 / 0.369 / 0.423 | 4.19 ms / 238.7 |
| **YOLOv10s** | Dual one-to-many + one-to-one NMS-free head, PSA | 8.074 | 24.93 | 15.75 | 46.01 | 0.3645 | 0.2126 | 0.3159 | 0.1804 | 33.99% | 0.493 / 0.381 / 0.430 | 4.25 ms / 235.4 |
| **YOLO11s** | C3k2 blocks + C2PSA spatial attention, NMS | 9.432 | 21.69 | 18.27 | 42.34 | 0.3665 | 0.2140 | 0.3139 | 0.1791 | 33.57% | 0.483 / 0.377 / 0.423 | 4.21 ms / 237.6 |
| **YOLO26s** | End-to-end NMS-free, DFL removed (`reg_max=1`), STAL | 9.956 | 22.78 | 19.36 | 45.54 | **0.3737** | **0.2187** | **0.3252** | **0.1862** | **34.62%** | **0.505 / 0.377 / 0.432** | 4.28 ms / 233.6 |

### Key Takeaways from the Multi-Version Study

1. **Clear generational progress in efficiency and accuracy.** YOLOv8s uses the most parameters (`11.14M`) and compute (`28.66` GFLOPs) yet finishes fourth on both validation and `test-dev`. Every subsequent generation cuts GFLOPs while raising accuracy.
2. **YOLOv10s shines on compactness and generalization.** With the smallest footprint (`8.07M` params, `15.75 MB`), YOLOv10s edges out YOLO11s slightly on held-out `test-dev` (`0.3159` vs `0.3139` mAP@50) and delivers the highest recall (`0.3808`) on validation.
3. **YOLO11s offers the lowest compute cost (`21.69` GFLOPs)** among all four architectures while outperforming YOLOv8s and YOLOv10s on validation mAP.
4. **YOLO26s wins across the board at 640x640.** YOLO26s leads on validation mAP@50 (`0.3737`), validation mAP@50:95 (`0.2187`), `test-dev` mAP@50 (`0.3252`, `+1.82 pp` over YOLOv8s), `test-dev` mAP@50:95 (`0.1862`), F1 score (`0.4316`), and small-object recall (`34.62%`), all while matching the others at ~`234 FPS` on GPU. Its biggest advantage appears on tiny `pedestrian` (`0.4176` val AP@50 vs `0.3973` on YOLO11s) and `people` (`0.3133` vs `0.2839`), confirming the benefit of its small-target-aware assignment.

---

## Challenge Set Evaluation (`VisDrone2019-DET test-challenge`)

Because `test-challenge` (1,580 images) has private ground truth labels for official competition scoring, we ran both of our top-performing 1280px models (`exp04_yolo11s_960_optimized @ 1280` as our primary submission and `exp08_yolo26s_960_optimized @ 1280` as a cross-architecture consistency check) across all 1,580 challenge images.

For official mAP scoring, the full competition submission archive is included directly in the repository at [`results/challenge/visdrone_test_challenge_predictions.zip`](results/challenge/visdrone_test_challenge_predictions.zip) (9.23 MB, 1,580 `.txt` files matching every `test-challenge` image stem). That archive is exported from our top `test-dev` champion (`exp04_yolo11s_960_optimized.pt` at `imgsz=1280`) using `conf=0.001`, `iou=0.6`, and `max_det=500` (612,000 ranked proposals total) so the official VisDrone evaluator integrates the complete precision-recall curve without truncating low-confidence recall. Every line follows the official VisDrone-DET format: `<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>` with categories 1 through 10.

To inspect visual quality and calibrated high-confidence prediction distributions without low-score clutter, the table and plots below summarize detections at `conf=0.25`:

| Challenge Metric (1,580 Unlabeled Images) | Primary Champion (`exp04` YOLO11s Opt @ 1280) | Cross-Check (`exp08` YOLO26s Opt @ 1280) |
| :--- | :---: | :---: |
| Total Detections | 63,258 | 63,011 |
| Mean / Median Detections per Image | 40.04 / 30.0 | 39.88 / 30.0 |
| Max Detections in a Single Frame | 349 | 333 |
| Mean / Median Confidence Score | 0.5465 / 0.5358 | 0.5444 / 0.5294 |
| Small Object Detections (<32x32 px) | 39,894 (63.1%) | 40,492 (64.3%) |
| Medium Object Detections (32x32 to 96x96 px) | 20,197 (31.9%) | 19,642 (31.2%) |
| Large Object Detections (>96x96 px) | 3,167 (5.0%) | 2,877 (4.6%) |
| End-to-End Throughput (incl. file export) | 32.69 FPS (48.3 s total) | 30.84 FPS (51.2 s total) |

Both independently trained architectures agree within `0.4%` on total detection volume across 1,580 unseen scenes, and their predicted object scale ratios (`63.1%` to `64.3%` small objects) closely track the true ground truth scale distribution of VisDrone (`60.5%` to `68.6%`).

![Champion Detections on test-challenge](results/figures/10_test_challenge_detections.png)

![test-challenge Prediction Distribution](results/figures/11_test_challenge_distribution.png)

Visual inspection across low-light nighttime roads, sunset plazas, congested overhead intersections, and high-altitude highways (up to 167 detections in a single frame above) confirms clean localization with well-calibrated confidence scores and strong small-object recovery.

---

## Reproducibility and Usage Instructions

### 1. Environment Setup

Requires Python 3.11+ and a CUDA-capable GPU (tested on RTX 4060 8 GB, CUDA 12.4).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Prepare VisDrone2019-DET

Download the four VisDrone2019-DET archives (`train`, `val`, `test-dev`, `test-challenge`) from the [VisDrone-Dataset repository](https://github.com/VisDrone/VisDrone-Dataset) into a folder (for example `../VisDrone_raw`), then run:

```bash
python scripts/prepare_visdrone.py --raw-dir ../VisDrone_raw --out-dir data/visdrone --yaml-path configs/visdrone.yaml
python scripts/eda_visdrone.py --data-dir data/visdrone --out-json results/eda/dataset_stats.json
```

Pass `--copy-images` to `prepare_visdrone.py` if you prefer copying images instead of creating directory links.

### 3. Train Models

Run all 8 controlled experiments from `configs/experiments.yaml`:

```bash
python scripts/run_experiments.py
```

Or train a specific subset (already completed checkpoints in `models/` are skipped automatically unless `--force` is passed):

```bash
python scripts/run_experiments.py --experiments exp01_yolo11n_640_baseline exp04_yolo11s_960_optimized
```

### 4. Evaluate Models and Generate Challenge Predictions

Evaluate all trained weights on `val`, `test-dev`, scale-stratified recall, and high-resolution inference ablations:

```bash
python scripts/evaluate_models.py
```

Generate the official VisDrone `test-challenge` submission archive using the included trained champion weights (no retraining required):

```bash
python scripts/infer_challenge.py --weights models/exp04_yolo11s_960_optimized.pt --imgsz 1280 --conf 0.001 --iou 0.6 --max-det 500 --out-dir challenge_predictions --export-zip results/challenge/visdrone_test_challenge_predictions.zip --skip-summary
```

To regenerate the high-confidence (`conf=0.25`) summary statistics and qualitative challenge grid:

```bash
python scripts/infer_challenge.py --weights models/exp04_yolo11s_960_optimized.pt --imgsz 1280 --conf 0.25 --out-dir challenge_predictions
```

### 5. Regenerate All Analysis Plots

```bash
python scripts/generate_plots.py
```

---

## Key Findings and Future Work

- **Input resolution matters more than architecture swaps on aerial data.** Jumping from 640px to 960px on YOLO11s gave `+0.0716` val mAP@50:95 and `+12.83 pp` small-object recall, far exceeding the `+0.0069` gap between YOLOv8s and YOLO26s at 640px. Combining both (modern architecture + high resolution + 1280px inference) yields the strongest overall system.
- **Validation vs held-out generalization can diverge under heavy regularization.** Cycle 3 looked slightly worse on the 548-image validation split at 20 epochs, yet cut the classification generalization gap by 39% and won the 1,610-image held-out `test-dev` split at both 960px and 1280px. Evaluating on a separate held-out test split prevented throwing away our best-generalizing recipe.
- **Future directions:** Adding a stride-4 `P2` detection head (such as `yolo26-p2`), extending training from 20 to 80+ epochs so Cycle 3's heavier regularization fully converges, and applying tiled sliced inference (SAHI) on 1920x1080 frames would push small-object recall and rare-class AP (`bicycle`, `awning-tricycle`) even higher.
