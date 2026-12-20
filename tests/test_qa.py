import geopandas as gpd
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from bench.data.qa import OUTLINE_RGB, overlay, pick_sample, summarize, to_pixels


def index(n_buildings: list[int], valid: list[float] | None = None) -> gpd.GeoDataFrame:
    n = len(n_buildings)
    return gpd.GeoDataFrame(
        {
            "tile_id": [f"c{i:02d}_r00" for i in range(n)],
            "n_buildings": n_buildings,
            "valid_frac": valid or [1.0] * n,
        },
        geometry=[box(i * 96, 0, (i + 1) * 96, 96) for i in range(n)],
        crs="EPSG:2193",
    )


def labels() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"building_id": [1, 1, 2], "tile_id": ["c00_r00", "c01_r00", "c01_r00"]},
        geometry=[box(90, 0, 96, 10), box(96, 0, 100, 10), box(110, 10, 120, 20)],
        crs="EPSG:2193",
    )


def test_summarize_counts() -> None:
    s = summarize(index([1, 2, 0], valid=[1.0, 0.5, 1.0]), labels())
    assert s["n_tiles"] == 3
    assert s["n_tiles_partial_imagery"] == 1
    assert s["min_valid_frac"] == 0.5
    assert s["n_tiles_without_buildings"] == 1
    assert s["buildings_per_tile"]["max"] == 2
    assert s["n_label_pieces"] == 3
    assert s["n_unique_buildings"] == 2  # building 1 was split across two tiles
    assert s["label_area_m2"] == pytest.approx(60 + 40 + 100)


def test_pick_sample_includes_busiest_and_empty_and_is_seeded() -> None:
    idx = index([3, 9, 0, 4, 5, 6])
    first = pick_sample(idx, 4, seed=0)
    assert first[:2] == ["c01_r00", "c02_r00"]  # busiest, then one with no buildings
    assert len(first) == len(set(first)) == 4
    assert pick_sample(idx, 4, seed=0) == first


def test_pick_sample_caps_at_available_tiles() -> None:
    assert len(pick_sample(index([1, 2]), 10, seed=0)) == 2


def test_to_pixels_flips_y() -> None:
    pts = to_pixels(box(0, 0, 15, 15), bounds=(0, 0, 96, 96), gsd=0.15)
    assert (0.0, 640.0) in pts  # south-west corner -> bottom-left pixel
    assert (100.0, 540.0) in pts  # (15 m, 15 m) -> 100 px right, 100 px up from the bottom


def test_overlay_draws_without_changing_input() -> None:
    img = Image.new("RGB", (640, 640), "black")
    out = overlay(img, [box(15, 15, 30, 30)], (0, 0, 96, 96), 0.15)
    assert np.asarray(img).max() == 0  # original untouched
    assert tuple(np.asarray(out)[540, 150]) == OUTLINE_RGB  # on the polygon's bottom edge
