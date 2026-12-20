import pytest
from shapely.geometry import box

from bench.eval.tiles import iou, match, parse_yolo_labels, polygon, prf, tile_type


def test_polygon_rejects_degenerate_and_fixes_bowtie() -> None:
    assert polygon([(0, 0), (1, 1)]) is None
    assert polygon([(0, 0), (1, 1), (2, 2)]) is None  # zero area
    bowtie = polygon([(0, 0), (2, 2), (2, 0), (0, 2)])  # self-intersecting
    assert bowtie is not None and bowtie.is_valid and bowtie.area == pytest.approx(1.0)


def test_parse_yolo_labels_scales_to_pixels() -> None:
    polys = parse_yolo_labels("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", size=640)
    assert len(polys) == 1
    assert polys[0].bounds == pytest.approx((64, 64, 128, 128))
    assert parse_yolo_labels("", size=640) == []  # background tile


def test_iou() -> None:
    assert iou(box(0, 0, 2, 2), box(0, 0, 2, 2)) == 1.0
    assert iou(box(0, 0, 2, 2), box(1, 0, 3, 2)) == pytest.approx(1 / 3)
    assert iou(box(0, 0, 1, 1), box(5, 5, 6, 6)) == 0.0


def test_match_counts_hits_false_positives_and_misses() -> None:
    labels = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)]
    preds = [box(0, 0, 10, 9), box(100, 100, 110, 110), box(20, 0, 30, 10)]
    m = match(preds, [0.9, 0.8, 0.7], labels)
    assert sorted(m.pairs) == [(0, 0), (2, 1)]
    assert m.false_positives == [1]
    assert m.missed == [2]


def test_match_gives_each_label_to_the_most_confident_prediction() -> None:
    labels = [box(0, 0, 10, 10)]
    preds = [box(0, 0, 10, 10), box(0, 0, 10, 9)]  # duplicate detections of one building
    m = match(preds, [0.4, 0.9], labels)
    assert m.pairs == [(1, 0)]
    assert m.false_positives == [0]


def test_match_rejects_low_overlap() -> None:
    # one roof labelled as two halves, predicted as one: IoU exactly 0.5 with the first half counts
    labels = [box(0, 0, 10, 10), box(10, 0, 20, 10)]
    m = match([box(0, 0, 20, 10)], [0.9], labels)
    assert len(m.pairs) == 1 and len(m.missed) == 1
    m = match([box(0, 0, 25, 10)], [0.9], labels)  # IoU 0.4: a false positive and two misses
    assert m.pairs == [] and m.false_positives == [0] and m.missed == [0, 1]


def test_tile_type() -> None:
    assert tile_type([], 300) == "empty"
    assert tile_type([120, 150, 900], 300) == "small"
    assert tile_type([120, 400, 900], 300) == "large"


def test_prf() -> None:
    assert prf(3, 1, 2) == {"precision": 0.75, "recall": 0.6, "f1": 0.6667}
    assert prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
