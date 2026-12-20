from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import yaml
from PIL import Image
from shapely.geometry import Polygon, box

from bench.data.yolo import assign_splits, export_yolo, yolo_line

SPLITS = {"train": (0, 1), "val": (2, 2), "test": (3, 3)}
GSD = 0.15
SIZE = 640  # 96 m tiles


def test_assign_splits_by_column() -> None:
    out = assign_splits(pd.Series([0, 1, 2, 3]), SPLITS)
    assert out.tolist() == ["train", "train", "val", "test"]


def test_assign_splits_raises_on_column_outside_splits() -> None:
    with pytest.raises(ValueError, match=r"\[4\]"):
        assign_splits(pd.Series([0, 4]), SPLITS)


def test_yolo_line_normalises_and_flips_y() -> None:
    # 9.6 m x 9.6 m square in the tile's south-west corner -> bottom-left 10% of the image
    line = yolo_line(box(0, 0, 9.6, 9.6), (0, 0, 96, 96), GSD, SIZE)
    parts = line.split()
    assert parts[0] == "0"
    pts = {(float(x), float(y)) for x, y in zip(parts[1::2], parts[2::2], strict=True)}
    assert pts == {(0.1, 1.0), (0.1, 0.9), (0.0, 0.9), (0.0, 1.0)}
    assert len(parts) == 1 + 2 * 4  # closing point dropped


def test_yolo_line_clamps_to_image_and_ignores_holes() -> None:
    ring = [(-0.01, 0), (96.01, 0), (96, 96), (0, 96)]
    hole = [(40, 40), (50, 40), (50, 50), (40, 50)]
    parts = yolo_line(Polygon(ring, [hole]), (0, 0, 96, 96), GSD, SIZE).split()
    coords = [float(c) for c in parts[1:]]
    assert min(coords) == 0.0 and max(coords) == 1.0
    assert len(coords) == 2 * 4  # outer ring only


def make_dataset(tmp_path: Path) -> tuple[Path, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    processed = tmp_path / "processed"
    (processed / "tiles").mkdir(parents=True)
    ids = [f"c{c:02d}_r00" for c in range(4)]
    for tid in ids:
        Image.new("RGB", (SIZE, SIZE)).save(processed / "tiles" / f"{tid}.png")
    index = gpd.GeoDataFrame(
        {"tile_id": ids, "col": range(4), "row": 0},
        geometry=[box(c * 96, 0, (c + 1) * 96, 96) for c in range(4)],
        crs="EPSG:2193",
    )
    labels = gpd.GeoDataFrame(
        {"building_id": [1, 2, 3], "tile_id": ["c00_r00", "c00_r00", "c03_r00"]},
        geometry=[box(10, 10, 20, 20), box(30, 30, 40, 40), box(300, 10, 310, 20)],
        crs="EPSG:2193",
    )
    return processed, index, labels


def test_export_writes_split_layout(tmp_path: Path) -> None:
    processed, index, labels = make_dataset(tmp_path)
    out = tmp_path / "yolo"
    counts = export_yolo(processed, index, labels, SPLITS, GSD, SIZE, out)

    assert counts == {
        "train": {"tiles": 2, "buildings": 2},
        "val": {"tiles": 1, "buildings": 0},
        "test": {"tiles": 1, "buildings": 1},
    }
    assert (out / "images" / "train" / "c00_r00.png").is_symlink()
    assert len((out / "labels" / "train" / "c00_r00.txt").read_text().splitlines()) == 2
    assert (out / "labels" / "val" / "c02_r00.txt").read_text() == ""  # background tile
    # the test building at x 300-310 m sits 12-22 m into tile c03 (288-384 m)
    first = (out / "labels" / "test" / "c03_r00.txt").read_text().split()
    assert 0.0 < float(first[1]) < 0.25

    meta = yaml.safe_load((out / "dataset.yaml").read_text())
    assert meta["path"] == str(out.resolve())
    assert (meta["train"], meta["val"], meta["test"]) == (
        "images/train",
        "images/val",
        "images/test",
    )
    assert meta["names"] == {0: "building"}


def test_export_refuses_non_empty_out_dir(tmp_path: Path) -> None:
    processed, index, labels = make_dataset(tmp_path)
    out = tmp_path / "yolo"
    out.mkdir()
    (out / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        export_yolo(processed, index, labels, SPLITS, GSD, SIZE, out)


def test_export_raises_on_missing_tile_image(tmp_path: Path) -> None:
    processed, index, labels = make_dataset(tmp_path)
    (processed / "tiles" / "c01_r00.png").unlink()
    with pytest.raises(FileNotFoundError, match="c01_r00"):
        export_yolo(processed, index, labels, SPLITS, GSD, SIZE, tmp_path / "yolo")
