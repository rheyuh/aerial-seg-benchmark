"""Per-tile scoring of predictions against labels, to find where the model does well and badly.

Everything is in image pixels (origin top-left). A prediction is a true positive if its mask
overlaps an unmatched label with IoU >= 0.5; predictions are matched in order of confidence, as in
COCO evaluation. The headline numbers still come from Ultralytics (`bench.cli evaluate`); this
module only explains them.
"""

from dataclasses import dataclass
from statistics import median

from shapely.geometry import Polygon
from shapely.validation import make_valid

IOU_THRESHOLD = 0.5


def polygon(points: list[tuple[float, float]]) -> Polygon | None:
    """Valid polygon from a ring of points, or None if it has no area."""
    if len(points) < 3:
        return None
    poly = Polygon(points)
    if not poly.is_valid:
        fixed = make_valid(poly)
        polys = [g for g in getattr(fixed, "geoms", [fixed]) if isinstance(g, Polygon)]
        if not polys:
            return None
        poly = max(polys, key=lambda p: p.area)
    return poly if poly.area > 0 else None


def parse_yolo_labels(text: str, size: int) -> list[Polygon]:
    """Label polygons in pixels from a YOLO-seg label file (`class x1 y1 x2 y2 ...`, 0-1)."""
    polys = []
    for line in text.splitlines():
        values = [float(v) for v in line.split()[1:]]
        pts = [(x * size, y * size) for x, y in zip(values[::2], values[1::2], strict=True)]
        poly = polygon(pts)
        if poly is None:
            raise ValueError(f"Label line has no area: {line[:60]}")
        polys.append(poly)
    return polys


def iou(a: Polygon, b: Polygon) -> float:
    inter = a.intersection(b).area
    return 0.0 if inter == 0 else inter / (a.area + b.area - inter)


@dataclass(frozen=True)
class Matches:
    pairs: list[tuple[int, int]]  # (prediction index, label index)
    false_positives: list[int]  # prediction indices
    missed: list[int]  # label indices


def match(preds: list[Polygon], confs: list[float], labels: list[Polygon]) -> Matches:
    """Greedy one-to-one matching, most confident prediction first, IoU >= 0.5."""
    if len(preds) != len(confs):
        raise ValueError("preds and confs must have the same length")
    free = set(range(len(labels)))
    pairs, fps = [], []
    for p in sorted(range(len(preds)), key=lambda i: -confs[i]):
        best, best_iou = None, IOU_THRESHOLD
        for g in free:
            if preds[p].intersects(labels[g]):
                score = iou(preds[p], labels[g])
                if score >= best_iou:
                    best, best_iou = g, score
        if best is None:
            fps.append(p)
        else:
            pairs.append((p, best))
            free.discard(best)
    return Matches(pairs, sorted(fps), sorted(free))


def tile_type(label_areas_m2: list[float], large_m2: float) -> str:
    """'large' if the tile's median building is at least `large_m2` (warehouses, retail,
    commercial), 'small' if smaller (houses, townhouses), 'empty' if it has no buildings."""
    if not label_areas_m2:
        return "empty"
    return "large" if median(label_areas_m2) >= large_m2 else "small"


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
