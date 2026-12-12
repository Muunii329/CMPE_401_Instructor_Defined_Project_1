import argparse
import gc
import json
import shutil
import time
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO


TRAIN_KEYS = [
    "epochs",
    "imgsz",
    "batch",
    "nbs",
    "optimizer",
    "lr0",
    "lrf",
    "cos_lr",
    "weight_decay",
    "warmup_epochs",
    "mosaic",
    "mixup",
    "copy_paste",
    "scale",
    "close_mosaic",
    "seed",
    "workers",
    "device",
    "patience",
    "amp",
    "deterministic",
    "plots",
    "save",
    "val",
]


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_yaml(data_yaml_path: Path, runtime_dir: Path) -> Path:
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_path = Path(cfg["path"])
    if not raw_path.is_absolute():
        raw_path = (Path.cwd() / raw_path).resolve()
    cfg["path"] = raw_path.as_posix()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = runtime_dir / "visdrone_resolved.yaml"
    with open(resolved_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return resolved_path


def run_single_experiment(exp_name: str, defaults: dict, exp_cfg: dict, runs_root: Path, force: bool) -> dict:
    merged = {**defaults, **exp_cfg}
    models_dir = Path("models")
    histories_dir = Path("results/metrics/training_histories")
    meta_dir = Path("results/metrics/run_meta")
    models_dir.mkdir(parents=True, exist_ok=True)
    histories_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    target_weights = models_dir / f"{exp_name}.pt"
    target_history = histories_dir / f"{exp_name}_results.csv"
    target_meta = meta_dir / f"{exp_name}.json"

    if target_weights.exists() and target_history.exists() and target_meta.exists() and not force:
        print(f"Skipping {exp_name} (already completed)")
        return json.loads(target_meta.read_text(encoding="utf-8"))

    data_yaml = resolve_data_yaml(Path(merged["data"]), runs_root)
    train_kwargs = {k: merged[k] for k in TRAIN_KEYS if k in merged}
    train_kwargs["data"] = str(data_yaml)
    train_kwargs["project"] = str(runs_root.resolve())
    train_kwargs["name"] = exp_name
    train_kwargs["exist_ok"] = True

    print(f"Starting {exp_name}: model={merged['model']}, imgsz={merged['imgsz']}, epochs={merged['epochs']}, batch={merged['batch']}")
    start_time = time.perf_counter()
    model = YOLO(merged["model"])
    model.train(**train_kwargs)
    elapsed_sec = time.perf_counter() - start_time

    run_dir = runs_root / exp_name
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"
    shutil.copy2(best_pt, target_weights)

    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, target_history)

    cm_dir = Path("results/metrics/confusion_matrices")
    cm_dir.mkdir(parents=True, exist_ok=True)
    for cm_name in ["confusion_matrix.png", "confusion_matrix_normalized.png"]:
        cm_src = run_dir / cm_name
        if cm_src.exists():
            shutil.copy2(cm_src, cm_dir / f"{exp_name}_{cm_name}")

    meta = {
        "exp_name": exp_name,
        "group": merged.get("group", ""),
        "stage": merged.get("stage", ""),
        "label": merged.get("label", exp_name),
        "model": merged["model"],
        "imgsz": merged["imgsz"],
        "batch": merged["batch"],
        "epochs": merged["epochs"],
        "cos_lr": merged.get("cos_lr", False),
        "weight_decay": merged.get("weight_decay", 0.0005),
        "copy_paste": merged.get("copy_paste", 0.0),
        "mixup": merged.get("mixup", 0.0),
        "scale": merged.get("scale", 0.5),
        "train_time_sec": round(elapsed_sec, 2),
        "train_time_min": round(elapsed_sec / 60.0, 2),
        "weights_path": target_weights.as_posix(),
        "weights_size_mb": round(target_weights.stat().st_size / (1024 * 1024), 2),
    }
    target_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Finished {exp_name} in {meta['train_time_min']:.2f} min ({meta['weights_size_mb']:.2f} MB)")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--experiments", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/detect"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    defaults = cfg["defaults"]
    if args.epochs is not None:
        defaults["epochs"] = args.epochs

    all_exps = cfg["experiments"]
    selected = args.experiments if args.experiments else list(all_exps.keys())

    for exp_name in selected:
        if exp_name not in all_exps:
            raise ValueError(f"Unknown experiment: {exp_name}")
        run_single_experiment(exp_name, defaults, all_exps[exp_name], args.runs_dir, args.force)


if __name__ == "__main__":
    main()
