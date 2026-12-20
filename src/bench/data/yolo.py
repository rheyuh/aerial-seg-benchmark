"""Spatial train/val/test split and export of the tile dataset in Ultralytics YOLO-seg format.

Layout written to `out_dir` (Ultralytics finds each label by swapping /images/ for /labels/):

    images/{train,val,test}/<tile_id>.png   symlinks to processed/tiles/, so nothing is copied
    labels/{train,val,test}/<tile_id>.txt   one line per building: `0 x1 y1 x2 y2 ...`, normalised
    dataset.yaml

Tiles without buildings get an empty label file, so they are used as background examples.
"""

import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml
from shapely.geometry import Polygon

from bench.config import SPLIT_NAMES
from bench.data.imagery import Bounds
from bench.data.qa import to_pixels

CLASS_ID = 0
CLASS_NAME = "building"


def assign_splits(cols: pd.Series, splits: dict[str, tuple[int, int]]) -> pd.Series:
    """Split name for each tile column; raises if any column falls outside every split."""
    out = pd.Series(pd.NA, index=cols.index, dtype="object")
    for name, (first, last) in splits.items():
        out[cols.between(first, last)] = name
    missing = sorted(cols[out.isna()].unique().tolist())
    if missing:
        raise ValueError(f"Tile columns {missing} are not in any split {splits}")
    return out


def yolo_line(poly: Polygon, bounds: Bounds, gsd: float, tile_size: int) -> str:
    """One label line: class id, then the outer ring as x y pairs in 0-1 (origin top-left).

    YOLO polygons cannot hold holes, so interior rings (courtyards) are filled in.
    """
    pts = to_pixels(poly, bounds, gsd)[:-1]  # drop the closing point that repeats the first
    if len(pts) < 3:
        raise ValueError(f"Polygon with {len(pts)} vertices cannot be a label")
    coords = []
    for x, y in pts:
        coords += [min(max(x / tile_size, 0.0), 1.0), min(max(y / tile_size, 0.0), 1.0)]
    return " ".join([str(CLASS_ID)] + [f"{c:.6f}" for c in coords])


def export_yolo(
    processed_dir: Path,
    index: gpd.GeoDataFrame,
    labels: gpd.GeoDataFrame,
    splits: dict[str, tuple[int, int]],
    gsd: float,
    tile_size: int,
    out_dir: Path,
) -> dict[str, dict[str, int]]:
    """Write the YOLO dataset and return tile and building counts per split."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; remove it first")
    unknown = set(labels["tile_id"]) - set(index["tile_id"])
    if unknown:
        raise ValueError(f"Labels refer to {len(unknown)} tiles missing from the index")

    index = index.assign(split=assign_splits(index["col"], splits))
    by_tile = {tid: group.geometry for tid, group in labels.groupby("tile_id")}
    for name in SPLIT_NAMES:
        (out_dir / "images" / name).mkdir(parents=True)
        (out_dir / "labels" / name).mkdir(parents=True)

    counts = {name: {"tiles": 0, "buildings": 0} for name in SPLIT_NAMES}
    for tile in index.itertuples():
        image = (processed_dir / "tiles" / f"{tile.tile_id}.png").resolve()
        if not image.is_file():
            raise FileNotFoundError(f"Tile image missing: {image}")
        os.symlink(image, out_dir / "images" / tile.split / image.name)
        polys = by_tile.get(tile.tile_id, [])
        lines = [yolo_line(p, tile.geometry.bounds, gsd, tile_size) for p in polys]
        label_path = out_dir / "labels" / tile.split / f"{tile.tile_id}.txt"
        label_path.write_text("".join(line + "\n" for line in lines))
        counts[tile.split]["tiles"] += 1
        counts[tile.split]["buildings"] += len(lines)

    (out_dir / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml(out_dir), sort_keys=False))
    return counts


def dataset_yaml(out_dir: Path) -> dict[str, Any]:
    return {
        "path": str(out_dir.resolve()),
        **{name: f"images/{name}" for name in SPLIT_NAMES},
        "names": {CLASS_ID: CLASS_NAME},
    }
