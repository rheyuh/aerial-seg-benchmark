"""Per-tile scores on val and test, a comparison by tile type, and example images for the README.

Colours in the example images:
    green  = prediction that matches a LINZ building (IoU >= 0.5)
    red    = false positive: prediction with no matching LINZ building
    yellow = missed: LINZ building with no matching prediction
"""

import csv
import json
from pathlib import Path
from statistics import median
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from bench.eval.tiles import Matches, match, parse_yolo_labels, polygon, prf, tile_type

GREEN, RED, YELLOW = (0, 220, 0), (255, 40, 40), (255, 220, 0)
MIN_LABELS_FOR_GOOD = 8  # a "good" example should show more than a couple of buildings


def predict_split(
    weights: Path, images_dir: Path, conf: float, imgsz: int
) -> dict[str, tuple[list[Polygon], list[float]]]:
    """Predicted mask polygons (pixels) and confidences per tile id."""
    from ultralytics import YOLO

    out: dict[str, tuple[list[Polygon], list[float]]] = {}
    model = YOLO(str(weights))
    for r in model.predict(
        source=str(images_dir),
        conf=conf,
        imgsz=imgsz,
        retina_masks=True,
        stream=True,
        verbose=False,
    ):
        polys, confs = [], []
        if r.masks is not None:
            for xy, c in zip(r.masks.xy, r.boxes.conf.tolist(), strict=True):
                poly = polygon([(float(x), float(y)) for x, y in xy])
                if poly is not None:
                    polys.append(poly)
                    confs.append(float(c))
        out[Path(r.path).stem] = (polys, confs)
    return out


def score_tile(
    tile_id: str,
    split: str,
    preds: list[Polygon],
    confs: list[float],
    labels: list[Polygon],
    gsd: float,
    large_m2: float,
) -> tuple[dict[str, Any], Matches]:
    m = match(preds, confs, labels)
    areas = [p.area * gsd * gsd for p in labels]
    row = {
        "tile_id": tile_id,
        "split": split,
        "tile_type": tile_type(areas, large_m2),
        "labels": len(labels),
        "predictions": len(preds),
        "tp": len(m.pairs),
        "fp": len(m.false_positives),
        "fn": len(m.missed),
        "median_label_m2": round(median(areas), 1) if areas else 0.0,
        **prf(len(m.pairs), len(m.false_positives), len(m.missed)),
    }
    return row, m


def summarize_groups(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Totals and pooled precision/recall/F1 per split, overall and per tile type."""
    out: dict[str, dict[str, Any]] = {}
    for split in sorted({r["split"] for r in rows}):
        in_split = [r for r in rows if r["split"] == split]
        groups = {"all": in_split}
        for t in ("small", "large", "empty"):
            groups[t] = [r for r in in_split if r["tile_type"] == t]
        out[split] = {}
        for name, group in groups.items():
            tp, fp, fn = (sum(r[k] for r in group) for k in ("tp", "fp", "fn"))
            out[split][name] = {
                "tiles": len(group),
                "share_of_tiles": round(len(group) / len(in_split), 3),
                "labels": sum(r["labels"] for r in group),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                **prf(tp, fp, fn),
            }
    return out


def pick_examples(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Test tiles to show: best small-building tile, best large-building tile, most missed
    buildings, most false positives. Each tile is used once."""
    test = [r for r in rows if r["split"] == "test"]
    picks: dict[str, str] = {}

    def take(name: str, candidates: list[dict[str, Any]], key: str) -> None:
        for r in sorted(candidates, key=lambda r: (-r[key], r["tile_id"])):
            if r["tile_id"] not in picks.values():
                picks[name] = r["tile_id"]
                return

    busy = [r for r in test if r["labels"] >= MIN_LABELS_FOR_GOOD]
    take("good_small", [r for r in busy if r["tile_type"] == "small"], "f1")
    take("good_large", [r for r in busy if r["tile_type"] == "large"], "f1")
    take("missed", test, "fn")
    take("false_positive", test, "fp")
    return picks


def draw(
    image: Image.Image, preds: list[Polygon], labels: list[Polygon], m: Matches
) -> Image.Image:
    """Tile with matched (green), false positive (red) and missed (yellow) outlines + legend."""
    w, h = image.size
    out = Image.new("RGB", (w, h + 34), (255, 255, 255))
    out.paste(image.convert("RGB"), (0, 0))
    d = ImageDraw.Draw(out)

    def outline(poly: Polygon, colour: tuple[int, int, int]) -> None:
        d.line(list(poly.exterior.coords), fill=colour, width=3)

    for i in m.missed:
        outline(labels[i], YELLOW)
    for p, _ in m.pairs:
        outline(preds[p], GREEN)
    for p in m.false_positives:
        outline(preds[p], RED)

    font = ImageFont.load_default(size=18)
    x = 8
    for colour, text in ((GREEN, "correct"), (RED, "false positive"), (YELLOW, "missed (LINZ)")):
        d.rectangle([x, h + 10, x + 16, h + 26], fill=colour)
        d.text((x + 22, h + 8), text, fill=(0, 0, 0), font=font)
        x += 34 + int(d.textlength(text, font=font))
    return out


def make_figures(
    weights: Path,
    dataset_yaml: Path,
    gsd: float,
    conf: float,
    imgsz: int,
    large_m2: float,
    out: Path,
) -> dict[str, Any]:
    """Score val and test tile by tile, write per_tile.csv, by_tile_type.json and example JPGs."""
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it to redraw the figures")
    root = Path(yaml.safe_load(dataset_yaml.read_text())["path"])
    rows: list[dict[str, Any]] = []
    cache: dict[str, tuple[list[Polygon], list[Polygon], Matches]] = {}
    for split in ("val", "test"):
        predictions = predict_split(weights, root / "images" / split, conf, imgsz)
        for label_file in sorted((root / "labels" / split).glob("*.txt")):
            tid = label_file.stem
            if tid not in predictions:
                raise ValueError(f"No prediction for {split} tile {tid}")
            preds, confs = predictions[tid]
            labels = parse_yolo_labels(label_file.read_text(), imgsz)
            row, m = score_tile(tid, split, preds, confs, labels, gsd, large_m2)
            rows.append(row)
            if split == "test":
                cache[tid] = (preds, labels, m)

    out.mkdir(parents=True)
    with (out / "per_tile.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    examples = pick_examples(rows)
    for name, tid in examples.items():
        preds, labels, m = cache[tid]
        image = Image.open(root / "images" / "test" / f"{tid}.png")
        draw(image, preds, labels, m).save(out / f"{name}_{tid}.jpg", quality=90)
    summary = {
        "conf": conf,
        "iou": 0.5,
        "large_m2": large_m2,
        "note": "Pooled over tiles at one confidence; headline metrics are in metrics.json",
        "by_tile_type": summarize_groups(rows),
        "examples": examples,
    }
    (out / "by_tile_type.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary
