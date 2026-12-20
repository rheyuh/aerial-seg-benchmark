from typing import Any

from PIL import Image
from shapely.geometry import box

from bench.eval.figures import GREEN, RED, YELLOW, draw, pick_examples, summarize_groups
from bench.eval.tiles import Matches


def row(
    tid: str, split: str, kind: str, labels: int, tp: int, fp: int, fn: int, f1: float
) -> dict[str, Any]:
    return {"tile_id": tid, "split": split, "tile_type": kind, "labels": labels,
            "tp": tp, "fp": fp, "fn": fn, "f1": f1}  # fmt: skip


ROWS = [
    row("a", "test", "small", 10, 9, 1, 1, 0.9),
    row("b", "test", "small", 12, 11, 0, 1, 0.95),
    row("c", "test", "large", 9, 5, 2, 4, 0.6),
    row("d", "test", "large", 3, 0, 6, 3, 0.0),  # too few labels to be a "good" example
    row("e", "test", "empty", 0, 0, 2, 0, 0.0),
    row("v", "val", "small", 10, 10, 0, 0, 1.0),
]


def test_summarize_groups_pools_counts() -> None:
    s = summarize_groups(ROWS)
    assert s["test"]["all"]["tiles"] == 5
    assert s["test"]["large"] == {
        "tiles": 2,
        "share_of_tiles": 0.4,
        "labels": 12,
        "tp": 5,
        "fp": 8,
        "fn": 7,
        "precision": 0.3846,
        "recall": 0.4167,
        "f1": 0.4,
    }
    assert s["val"]["large"]["tiles"] == 0


def test_pick_examples_uses_each_tile_once() -> None:
    picks = pick_examples(ROWS)
    assert picks == {"good_small": "b", "good_large": "c", "missed": "d", "false_positive": "e"}


def test_draw_colours_and_legend() -> None:
    labels = [box(10, 10, 50, 50), box(100, 100, 140, 140)]
    preds = [box(10, 10, 50, 50), box(200, 200, 240, 240)]
    m = Matches(pairs=[(0, 0)], false_positives=[1], missed=[1])
    out = draw(Image.new("RGB", (300, 300)), preds, labels, m)
    assert out.size == (300, 334)  # legend strip below the tile
    assert out.getpixel((30, 10)) == GREEN
    assert out.getpixel((220, 200)) == RED
    assert out.getpixel((120, 100)) == YELLOW
