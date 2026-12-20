"""Quality checks on a prepared tile dataset: summary statistics and label overlay images."""

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from bench.data.imagery import Bounds

OUTLINE_RGB = (255, 0, 255)


def summarize(index: gpd.GeoDataFrame, labels: gpd.GeoDataFrame) -> dict[str, Any]:
    """Counts and distributions to check before training and to quote in data/README.md."""
    per_tile = index["n_buildings"]
    return {
        "n_tiles": int(len(index)),
        "n_tiles_partial_imagery": int((index["valid_frac"] < 1).sum()),
        "min_valid_frac": round(float(index["valid_frac"].min()), 4),
        "n_tiles_without_buildings": int((per_tile == 0).sum()),
        "buildings_per_tile": {
            q: float(per_tile.quantile(p))
            for q, p in [("p05", 0.05), ("median", 0.5), ("p95", 0.95), ("max", 1.0)]
        },
        "n_label_pieces": int(len(labels)),
        "n_unique_buildings": int(labels["building_id"].nunique()),
        "label_area_m2": round(float(labels.area.sum()), 1),
    }


def pick_sample(index: gpd.GeoDataFrame, n: int, seed: int) -> list[str]:
    """Tiles to inspect: the busiest, one without buildings (if any), then seeded random picks."""
    if n < 1:
        raise ValueError("n must be at least 1")
    picks = [index.loc[index["n_buildings"].idxmax(), "tile_id"]]
    empty = index[index["n_buildings"] == 0]
    if not empty.empty and n > 1:
        picks.append(empty.iloc[0]["tile_id"])
    rest = index[~index["tile_id"].isin(picks)]["tile_id"].to_numpy()
    rng = np.random.default_rng(seed)
    k = min(n - len(picks), len(rest))
    picks += sorted(rng.choice(rest, size=k, replace=False).tolist())
    return picks


def to_pixels(poly: Polygon, bounds: Bounds, gsd: float) -> list[tuple[float, float]]:
    """Map coordinates -> image pixel coordinates (origin top-left, y down)."""
    xmin, _, _, ymax = bounds
    return [((x - xmin) / gsd, (ymax - y) / gsd) for x, y in poly.exterior.coords]


def overlay(image: Image.Image, polys: list[Polygon], bounds: Bounds, gsd: float) -> Image.Image:
    """Copy of the tile with label outlines drawn on top."""
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    for poly in polys:
        draw.line(to_pixels(poly, bounds, gsd), fill=OUTLINE_RGB, width=2)
    return out


def write_overlays(
    processed_dir: Path,
    index: gpd.GeoDataFrame,
    labels: gpd.GeoDataFrame,
    tile_ids: list[str],
    gsd: float,
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = index.set_index("tile_id")
    paths = []
    for tid in tile_ids:
        img = Image.open(processed_dir / "tiles" / f"{tid}.png")
        polys = list(labels.loc[labels["tile_id"] == tid].geometry)
        path = out_dir / f"{tid}.jpg"
        overlay(img, polys, by_id.loc[tid].geometry.bounds, gsd).save(path, quality=90)
        paths.append(path)
    return paths
