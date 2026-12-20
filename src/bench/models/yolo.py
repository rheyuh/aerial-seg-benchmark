"""YOLO-seg training and test-set evaluation, all settings from one experiment config.

Ultralytics does the training loop, matching and mAP; this module only builds its arguments
from the config and records the results with enough context to reproduce them.
"""

import json
import time
from pathlib import Path
from typing import Any

from bench.config import ExperimentConfig

# Arguments the config may not set: they come from the command line or are fixed.
RESERVED = {"data", "project", "name", "seed", "deterministic", "exist_ok", "split"}


def train_args(cfg: ExperimentConfig, dataset_yaml: Path, runs_dir: Path) -> dict[str, Any]:
    """Keyword arguments for `YOLO.train`, from the config's `params` (minus `weights`)."""
    if cfg.model != "yolo":
        raise ValueError(f"Config {cfg.name} is for model {cfg.model!r}, not 'yolo'")
    if cfg.label_budget != 1.0:
        raise ValueError("Label budgets other than 1.0 are out of scope")
    params = dict(cfg.params)
    if "weights" not in params:
        raise ValueError(f"Config {cfg.name} needs params.weights, e.g. yolo11n-seg.pt")
    params.pop("weights")
    clash = RESERVED & params.keys()
    if clash:
        raise ValueError(f"params may not set {sorted(clash)}")
    return {
        **params,
        "data": str(dataset_yaml),
        "project": str(runs_dir.resolve()),  # Ultralytics nests relative paths under runs/<task>/
        "name": cfg.name,
        "seed": cfg.seed,
        "deterministic": True,
        "exist_ok": False,  # never overwrite an earlier run
    }


def fit(cfg: ExperimentConfig, dataset_yaml: Path, runs_dir: Path) -> Path:
    """Train and return the path of the best checkpoint (chosen on val, never on test)."""
    from ultralytics import YOLO

    args = train_args(cfg, dataset_yaml, runs_dir)
    start = time.perf_counter()
    YOLO(cfg.params["weights"]).train(**args)
    minutes = (time.perf_counter() - start) / 60
    run_dir = runs_dir / cfg.name
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished without {best}")
    (run_dir / "train_time.json").write_text(json.dumps({"minutes": round(minutes, 1)}) + "\n")
    return best


def f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def summarize(seg: Any, box: Any, speed: dict[str, float]) -> dict[str, Any]:
    """Headline numbers from Ultralytics' mask and box metrics (precision/recall at its best-F1
    confidence threshold, IoU 0.5)."""
    out: dict[str, Any] = {}
    for kind, m in (("mask", seg), ("box", box)):
        out[kind] = {
            "map50": round(float(m.map50), 4),
            "map50_95": round(float(m.map), 4),
            "precision": round(float(m.mp), 4),
            "recall": round(float(m.mr), 4),
            "f1": round(f1(float(m.mp), float(m.mr)), 4),
        }
    out["speed_ms_per_tile"] = {k: round(v, 2) for k, v in speed.items()}
    return out


def evaluate(cfg: ExperimentConfig, weights: Path, dataset_yaml: Path, out_dir: Path) -> Path:
    """Score `weights` once on the test split; write metrics.json and Ultralytics' plots."""
    import ultralytics
    from ultralytics import YOLO

    imgsz = cfg.params.get("imgsz", 640)
    metrics = YOLO(str(weights)).val(
        data=str(dataset_yaml),
        split="test",
        imgsz=imgsz,
        project=str(out_dir.resolve()),  # absolute, or Ultralytics nests it under runs/segment/
        name="test",
        exist_ok=False,
        plots=True,
    )
    result = {
        "run": cfg.name,
        "split": "test",
        "weights": str(weights),
        "ultralytics": ultralytics.__version__,
        "imgsz": imgsz,
        **summarize(metrics.seg, metrics.box, metrics.speed),
    }
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    return path
