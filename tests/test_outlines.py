import json
from pathlib import Path

import pytest

from bench.data.outlines import (
    archive_snapshot,
    gunzip_sha256,
    merge_pages,
    query_params,
    save_snapshot,
)
from bench.tracking import file_sha256

AOI = (1567000.0, 5177500.0, 1571000.0, 5180500.0)


def feature(oid: int) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        "properties": {"OBJECTID": oid},
    }


def page(*oids: int, crs: str = "EPSG:2193") -> dict:
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": [feature(o) for o in oids],
    }


def test_count_query_has_no_paging() -> None:
    p = query_params(AOI, 2193)
    assert p["returnCountOnly"] == "true"
    assert p["geometry"] == "1567000.0,5177500.0,1571000.0,5180500.0"
    assert "resultOffset" not in p


def test_page_query_is_ordered_and_in_aoi_crs() -> None:
    p = query_params(AOI, 2193, offset=4000)
    assert p["resultOffset"] == "4000"
    assert p["orderByFields"] == "OBJECTID"  # stable paging
    assert p["inSR"] == p["outSR"] == "2193"
    assert p["f"] == "geojson"


def test_merge_pages_combines_and_sorts() -> None:
    merged = merge_pages([page(3, 1), page(2)], expected_count=3, epsg=2193)
    assert [f["properties"]["OBJECTID"] for f in merged["features"]] == [1, 2, 3]
    assert merged["crs"]["properties"]["name"] == "EPSG:2193"


def test_merge_pages_raises_on_count_mismatch() -> None:
    with pytest.raises(ValueError, match="Downloaded 2 features, service reported 3"):
        merge_pages([page(1, 2)], expected_count=3, epsg=2193)


def test_merge_pages_raises_on_duplicates() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        merge_pages([page(1, 2), page(2, 3)], expected_count=4, epsg=2193)


def test_merge_pages_raises_on_wrong_crs() -> None:
    with pytest.raises(ValueError, match="does not match"):
        merge_pages([page(1, crs="EPSG:4326")], expected_count=1, epsg=2193)


def test_merge_pages_raises_when_empty() -> None:
    with pytest.raises(ValueError, match="No building outlines"):
        merge_pages([page()], expected_count=0, epsg=2193)


def test_save_snapshot_records_checksum(tmp_path: Path) -> None:
    collection = merge_pages([page(1, 2)], expected_count=2, epsg=2193)
    entry = save_snapshot(collection, tmp_path, "https://x/FeatureServer/0", AOI, "EPSG:2193")
    path = Path(entry["path"])
    assert path.parent == tmp_path and path.name.startswith("building_outlines_")
    assert entry["count"] == 2
    assert entry["sha256"] == file_sha256(path)
    assert json.loads(path.read_text())["features"][0]["properties"]["OBJECTID"] == 1


def test_archive_is_reproducible_and_matches_raw_hash(tmp_path: Path) -> None:
    raw = tmp_path / "building_outlines_2026-01-01.geojson"
    raw.write_text(json.dumps(page(1, 2, 3)))
    first = archive_snapshot(raw, tmp_path / "a")
    second = archive_snapshot(raw, tmp_path / "b")
    assert first.name == "building_outlines_2026-01-01.geojson.gz"
    assert first.read_bytes() == second.read_bytes()  # no timestamp or filename baked in
    assert gunzip_sha256(first) == file_sha256(raw)
