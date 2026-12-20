"""Cut the study area into fixed-size image tiles at the working resolution, with clipped labels.

Imagery is read at native resolution from the COGs listed in the manifest (lossless) and reduced
by an integer factor with a block mean. COG overviews are deliberately not used: LINZ's are
lossy and their resampling method is unrecorded.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.merge import merge
from shapely.geometry import box

from bench.data.imagery import Bounds, overlaps

MIN_BUILDING_AREA_M2 = 10.0  # LINZ's apparent minimum capture size
GDAL_ENV = {
    "AWS_NO_SIGN_REQUEST": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",  # don't list the bucket on every open
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


@dataclass(frozen=True)
class TileSpec:
    id: str
    col: int  # from the AOI's west edge
    row: int  # from the AOI's south edge
    bounds: Bounds


def tile_grid(aoi: Bounds, tile_size: int, gsd: float) -> list[TileSpec]:
    """Full, non-overlapping tiles laid from the AOI's south-west corner; partial edges dropped."""
    tile_m = round(tile_size * gsd, 6)
    xmin, ymin, xmax, ymax = aoi
    cols = math.floor(round((xmax - xmin) / tile_m, 6))
    rows = math.floor(round((ymax - ymin) / tile_m, 6))
    if cols < 1 or rows < 1:
        raise ValueError(f"AOI {aoi} is smaller than one {tile_m} m tile")
    return [
        TileSpec(
            id=f"c{c:02d}_r{r:02d}",
            col=c,
            row=r,
            bounds=(
                xmin + c * tile_m,
                ymin + r * tile_m,
                xmin + (c + 1) * tile_m,
                ymin + (r + 1) * tile_m,
            ),
        )
        for r in range(rows)
        for c in range(cols)
    ]


def downsample_factor(native_res: float, gsd: float) -> int:
    factor = gsd / native_res
    if abs(factor - round(factor)) > 1e-6 or round(factor) < 1:
        raise ValueError(f"Working GSD {gsd} is not an integer multiple of native {native_res}")
    return round(factor)


def block_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    """Mean over factor x factor blocks of a (bands, H, W) uint8 array, rounded half up."""
    bands, h, w = arr.shape
    if h % factor or w % factor:
        raise ValueError(f"Shape {arr.shape} is not divisible by {factor}")
    n = factor * factor
    sums = arr.reshape(bands, h // factor, factor, w // factor, factor).sum(
        axis=(2, 4), dtype=np.uint32
    )
    return ((sums + n // 2) // n).astype(np.uint8)


def block_all_valid(alpha: np.ndarray, factor: int) -> np.ndarray:
    """True where every native pixel in the block is opaque (alpha 255)."""
    h, w = alpha.shape
    return (alpha.reshape(h // factor, factor, w // factor, factor) == 255).all(axis=(1, 3))


def clip_outlines(outlines: gpd.GeoDataFrame, bounds: Bounds, min_area: float) -> gpd.GeoDataFrame:
    """Outlines clipped to one tile, split into single polygons, fragments < min_area dropped."""
    tile = box(*bounds)
    candidates = outlines.iloc[outlines.sindex.query(tile, predicate="intersects")]
    if candidates.empty:
        return candidates.iloc[0:0]
    clipped = gpd.clip(candidates, tile, keep_geom_type=True).explode(index_parts=False)
    clipped = clipped[clipped.geom_type == "Polygon"]
    return clipped[clipped.area >= min_area].reset_index(drop=True)


def sources_for(bounds: Bounds, manifest_tiles: list[dict[str, Any]]) -> list[str]:
    hrefs = [t["href"] for t in manifest_tiles if overlaps(tuple(t["bounds"]), bounds)]
    if not hrefs:
        raise ValueError(f"No source imagery covers tile bounds {bounds}")
    return hrefs


def read_native(hrefs: list[str], bounds: Bounds) -> tuple[np.ndarray, float]:
    """Mosaic of RGBA at native resolution for the bounds, plus the native pixel size."""
    with rasterio.Env(**GDAL_ENV):
        datasets = [rasterio.open(h) for h in hrefs]
        try:
            if any(ds.crs != datasets[0].crs for ds in datasets):
                raise ValueError(f"CRS mismatch among source tiles {hrefs}")
            native = datasets[0].res[0]
            arr, _ = merge(datasets, bounds=bounds, res=native, indexes=[1, 2, 3, 4])
        finally:
            for ds in datasets:
                ds.close()
    return arr, native


def make_tile(
    spec: TileSpec, manifest_tiles: list[dict[str, Any]], gsd: float, tiles_dir: Path
) -> dict[str, Any]:
    arr, native = read_native(sources_for(spec.bounds, manifest_tiles), spec.bounds)
    factor = downsample_factor(native, gsd)
    rgb = block_mean(arr[:3], factor)
    valid = block_all_valid(arr[3], factor)
    if not valid.any():
        raise ValueError(f"Tile {spec.id} has no valid imagery")
    rgb[:, ~valid] = 0
    Image.fromarray(rgb.transpose(1, 2, 0)).save(tiles_dir / f"{spec.id}.png", optimize=True)
    return {"tile_id": spec.id, "col": spec.col, "row": spec.row, "valid_frac": float(valid.mean())}


def tile_study_area(
    specs: list[TileSpec],
    manifest_tiles: list[dict[str, Any]],
    outlines: gpd.GeoDataFrame,
    gsd: float,
    out_dir: Path,
    crs: str,
    workers: int = 8,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Write one PNG per tile and return (tile index, clipped labels), both in `crs`."""
    if outlines.crs is None or outlines.crs.to_string() != gpd.GeoSeries(crs=crs).crs.to_string():
        raise ValueError(f"Outlines CRS {outlines.crs} does not match {crs}")
    tiles_dir = out_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(lambda s: make_tile(s, manifest_tiles, gsd, tiles_dir), specs))

    labels = []
    for spec in specs:
        clipped = clip_outlines(outlines, spec.bounds, MIN_BUILDING_AREA_M2)
        labels.append(clipped[["building_id", "geometry"]].assign(tile_id=spec.id))
    label_gdf = gpd.GeoDataFrame(pd.concat(labels, ignore_index=True), crs=crs)

    counts = label_gdf.groupby("tile_id").size()
    index = gpd.GeoDataFrame(rows, geometry=[box(*s.bounds) for s in specs], crs=crs)
    index["n_buildings"] = index["tile_id"].map(counts).fillna(0).astype(int)
    return index, label_gdf
