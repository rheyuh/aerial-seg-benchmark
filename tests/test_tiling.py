import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from bench.data.tiling import (
    block_all_valid,
    block_mean,
    clip_outlines,
    downsample_factor,
    sources_for,
    tile_grid,
)

AOI = (1567000.0, 5177500.0, 1571000.0, 5180500.0)


def test_tile_grid_keeps_only_full_tiles() -> None:
    specs = tile_grid(AOI, tile_size=640, gsd=0.15)
    assert len(specs) == 41 * 31 == 1271
    xmax = max(s.bounds[2] for s in specs)
    ymax = max(s.bounds[3] for s in specs)
    assert xmax == pytest.approx(1567000 + 41 * 96) and xmax <= AOI[2]
    assert ymax == pytest.approx(5177500 + 31 * 96) and ymax <= AOI[3]


def test_tile_grid_starts_south_west_and_tiles_touch() -> None:
    specs = {s.id: s for s in tile_grid(AOI, 640, 0.15)}
    first = specs["c00_r00"]
    assert first.bounds == pytest.approx((1567000, 5177500, 1567096, 5177596))
    assert specs["c01_r00"].bounds[0] == pytest.approx(first.bounds[2])  # no gap, no overlap
    assert specs["c00_r01"].bounds[1] == pytest.approx(first.bounds[3])


def test_tile_grid_raises_when_aoi_too_small() -> None:
    with pytest.raises(ValueError, match="smaller than one"):
        tile_grid((0, 0, 50, 50), 640, 0.15)


def test_downsample_factor() -> None:
    assert downsample_factor(0.075, 0.15) == 2
    with pytest.raises(ValueError, match="integer multiple"):
        downsample_factor(0.075, 0.2)


def test_block_mean_rounds_half_up() -> None:
    arr = np.array([[[0, 1, 10, 10], [1, 1, 10, 11], [255, 255, 0, 0], [255, 254, 0, 0]]], np.uint8)
    out = block_mean(arr, 2)
    # (0+1+1+1)/4 = 0.75 -> 1; (10+10+10+11)/4 = 10.25 -> 10; (255*3+254)/4 = 254.75 -> 255
    assert out.tolist() == [[[1, 10], [255, 0]]]
    assert out.dtype == np.uint8


def test_block_mean_rejects_indivisible_shape() -> None:
    with pytest.raises(ValueError, match="divisible"):
        block_mean(np.zeros((3, 5, 4), np.uint8), 2)


def test_block_all_valid_needs_every_pixel_opaque() -> None:
    alpha = np.array([[255, 255, 255, 0], [255, 255, 255, 255]], np.uint8)
    assert block_all_valid(alpha, 2).tolist() == [[True, False]]


def outlines(*polys: Polygon) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"building_id": list(range(len(polys)))}, geometry=list(polys), crs="EPSG:2193"
    )


def test_clip_outlines_clips_and_drops_small_fragments() -> None:
    tile = (0.0, 0.0, 96.0, 96.0)
    gdf = outlines(
        box(10, 10, 20, 20),  # inside, 100 m²: kept whole
        box(90, 10, 110, 30),  # crosses the east edge: 6 x 20 = 120 m² kept
        box(94, 50, 104, 60),  # crosses: 2 x 10 = 20 m² kept
        box(95, 70, 105, 79),  # crosses: 1 x 9 = 9 m² dropped (< 10 m²)
        box(200, 200, 210, 210),  # outside
    )
    clipped = clip_outlines(gdf, tile, 10.0)
    assert sorted(clipped["building_id"]) == [0, 1, 2]
    assert sorted(clipped.area.round(6)) == [20.0, 100.0, 120.0]


def test_clip_outlines_splits_multipart_results() -> None:
    # U-shape whose base lies outside the tile: clipping leaves two separate arms
    u = Polygon([(10, -10), (40, -10), (40, 30), (30, 30), (30, 0), (20, 0), (20, 30), (10, 30)])
    clipped = clip_outlines(outlines(u), (0.0, 0.0, 96.0, 96.0), 10.0)
    assert (clipped.geom_type == "Polygon").all()
    assert len(clipped) == 2  # the two arms
    assert sorted(clipped.area.round(6)) == [300.0, 300.0]


def test_clip_outlines_empty_tile() -> None:
    assert clip_outlines(outlines(box(500, 500, 510, 510)), (0, 0, 96, 96), 10.0).empty


def test_sources_for_raises_without_coverage() -> None:
    tiles = [{"href": "s3://b/a.tiff", "bounds": [0, 0, 240, 360]}]
    assert sources_for((10, 10, 106, 106), tiles) == ["s3://b/a.tiff"]
    with pytest.raises(ValueError, match="No source imagery"):
        sources_for((1000, 1000, 1096, 1096), tiles)
