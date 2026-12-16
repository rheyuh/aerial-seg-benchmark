import geopandas as gpd
import pytest

from bench.data.imagery import (
    ChecksumMismatchError,
    TileRecord,
    https_to_s3,
    overlaps,
    select_tiles,
    tile_record,
    verify_checksums,
    write_aoi,
)

COLLECTION = (
    "https://nz-imagery.s3.ap-southeast-2.amazonaws.com/canterbury/chc/rgb/2193/collection.json"
)


def tile(
    id_: str, bounds: tuple[float, float, float, float], checksum: str = "1220aa"
) -> TileRecord:
    return TileRecord(id=id_, href=f"s3://b/{id_}.tiff", checksum=checksum, bounds=bounds)


def test_https_to_s3() -> None:
    url = "https://nz-imagery.s3.ap-southeast-2.amazonaws.com/canterbury/x/BW23.tiff"
    assert https_to_s3(url) == "s3://nz-imagery/canterbury/x/BW23.tiff"


def test_https_to_s3_rejects_other_hosts() -> None:
    with pytest.raises(ValueError):
        https_to_s3("https://example.com/a.tiff")


@pytest.mark.parametrize(
    ("b", "expected"),
    [
        ((5, 5, 15, 15), True),  # partial overlap
        ((2, 2, 8, 8), True),  # inside
        ((10, 0, 20, 10), False),  # shares an edge only
        ((11, 11, 20, 20), False),  # disjoint
    ],
)
def test_overlaps(b: tuple[float, float, float, float], expected: bool) -> None:
    assert overlaps((0, 0, 10, 10), b) is expected


def test_select_tiles_keeps_overlapping_sorted() -> None:
    tiles = [tile("b", (5, 5, 15, 15)), tile("a", (0, 0, 4, 4)), tile("c", (50, 50, 60, 60))]
    assert [t.id for t in select_tiles(tiles, (0, 0, 10, 10))] == ["a", "b"]


def test_select_tiles_raises_when_empty() -> None:
    with pytest.raises(ValueError, match="No imagery tiles"):
        select_tiles([tile("a", (50, 50, 60, 60))], (0, 0, 10, 10))


def test_tile_record_reprojects_bbox_and_builds_s3_href() -> None:
    item = {
        "id": "BW23_500_098098",
        "bbox": [172.5462766, -43.4355285, 172.5492661, -43.4322753],
        "assets": {"visual": {"href": "./BW23_500_098098.tiff", "file:checksum": "1220ab"}},
    }
    rec = tile_record(
        item, COLLECTION.replace("collection.json", "BW23_500_098098.json"), "EPSG:2193"
    )
    assert rec.href == "s3://nz-imagery/canterbury/chc/rgb/2193/BW23_500_098098.tiff"
    xmin, ymin, xmax, ymax = rec.bounds
    assert 1_500_000 < xmin < xmax < 1_600_000  # NZTM eastings for Christchurch
    assert 5_100_000 < ymin < ymax < 5_250_000
    assert 200 < xmax - xmin < 300 and 300 < ymax - ymin < 400  # ~240 m x 360 m sheet


def manifest(*tiles: tuple[str, str]) -> dict:
    return {"tiles": [{"id": i, "checksum": c} for i, c in tiles]}


def test_verify_checksums_passes_when_equal() -> None:
    verify_checksums(manifest(("a", "1"), ("b", "2")), {"a": "1", "b": "2", "extra": "3"})


def test_verify_checksums_raises_on_change() -> None:
    with pytest.raises(ChecksumMismatchError, match=r"1 tile\(s\) changed \['b'\]"):
        verify_checksums(manifest(("a", "1"), ("b", "2")), {"a": "1", "b": "999"})


def test_verify_checksums_raises_on_missing() -> None:
    with pytest.raises(ChecksumMismatchError, match=r"1 missing \['b'\]"):
        verify_checksums(manifest(("a", "1"), ("b", "2")), {"a": "1"})


def test_write_aoi_roundtrip(tmp_path) -> None:
    path = tmp_path / "aoi.geojson"
    write_aoi(path, (1567000, 5177500, 1571000, 5180500), "EPSG:2193")
    gdf = gpd.read_file(path)
    assert gdf.crs.to_epsg() == 2193
    assert gdf.geometry.iloc[0].area == pytest.approx(12_000_000)
