"""Download a dated snapshot of building outlines for the study area from an ArcGIS layer.

The layer is live (it changes over time), so the snapshot's checksum and retrieval date are
recorded in a manifest; training and evaluation use the snapshot, never the live service.
"""

import gzip
import hashlib
import json
import shutil
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pyproj import CRS

from bench.data.imagery import Bounds, fetch_json
from bench.tracking import file_sha256

PAGE_SIZE = 2000  # the layer's maxRecordCount


def query_params(aoi: Bounds, epsg: int, offset: int | None = None) -> dict[str, str]:
    """Query for features intersecting the AOI envelope, in the AOI's CRS."""
    params = {
        "where": "1=1",
        "geometry": ",".join(str(v) for v in aoi),
        "geometryType": "esriGeometryEnvelope",
        "inSR": str(epsg),
        "spatialRel": "esriSpatialRelIntersects",
    }
    if offset is None:
        return {**params, "returnCountOnly": "true", "f": "json"}
    return {
        **params,
        "outSR": str(epsg),
        "outFields": "*",
        "orderByFields": "OBJECTID",
        "resultOffset": str(offset),
        "resultRecordCount": str(PAGE_SIZE),
        "f": "geojson",
    }


def query(layer_url: str, params: dict[str, str]) -> dict[str, Any]:
    result = fetch_json(f"{layer_url}/query?{urllib.parse.urlencode(params)}")
    if "error" in result:
        raise RuntimeError(f"ArcGIS query failed: {result['error']}")
    return result


def merge_pages(pages: list[dict[str, Any]], expected_count: int, epsg: int) -> dict[str, Any]:
    """Combine paged GeoJSON responses, checking CRS, duplicates and the total count."""
    features: list[dict[str, Any]] = []
    for page in pages:
        page_crs = page.get("crs", {}).get("properties", {}).get("name")
        if page_crs is None or CRS.from_user_input(page_crs).to_epsg() != epsg:
            raise ValueError(f"Page CRS {page_crs} does not match EPSG:{epsg}")
        features.extend(page["features"])
    ids = [f["properties"]["OBJECTID"] for f in features]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate OBJECTIDs across pages; paging is unstable")
    if len(features) != expected_count:
        raise ValueError(f"Downloaded {len(features)} features, service reported {expected_count}")
    if not features:
        raise ValueError("No building outlines intersect the study area")
    features.sort(key=lambda f: f["properties"]["OBJECTID"])
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": f"EPSG:{epsg}"}},
        "features": features,
    }


def download_outlines(layer_url: str, aoi: Bounds, crs: str) -> dict[str, Any]:
    epsg = CRS.from_user_input(crs).to_epsg()
    if epsg is None:
        raise ValueError(f"{crs} has no EPSG code")
    expected = query(layer_url, query_params(aoi, epsg))["count"]
    pages, offset = [], 0
    while True:
        page = query(layer_url, query_params(aoi, epsg, offset))
        pages.append(page)
        offset += len(page["features"])
        exceeded = page.get("properties", {}).get("exceededTransferLimit", False)
        if not exceeded or not page["features"]:
            break
    return merge_pages(pages, expected, epsg)


def save_snapshot(
    collection: dict[str, Any], raw_dir: Path, layer_url: str, aoi: Bounds, crs: str
) -> dict[str, Any]:
    """Write the snapshot to raw_dir and return its manifest entry."""
    now = datetime.now(UTC)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"building_outlines_{now:%Y-%m-%d}.geojson"
    path.write_text(json.dumps(collection, separators=(",", ":")) + "\n")
    return {
        "source": "LINZ NZ Building Outlines (layer 101290), LINZ ArcGIS Online",
        "layer_url": layer_url,
        "retrieved_at": now.isoformat(timespec="seconds"),
        "crs": crs,
        "aoi_bounds": list(aoi),
        "spatial_rel": "intersects (buildings crossing the AOI edge are included whole)",
        "count": len(collection["features"]),
        "path": str(path),
        "sha256": file_sha256(path),
    }


def archive_snapshot(path: Path, archive_dir: Path) -> Path:
    """Write a byte-for-byte reproducible gzip copy of the snapshot (mtime and name zeroed).

    The archive is committed so the exact labels survive changes to the live layer.
    Its uncompressed content has the same sha256 as the raw snapshot.
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    out = archive_dir / f"{path.name}.gz"
    with (
        path.open("rb") as src,
        out.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as dst,
    ):
        shutil.copyfileobj(src, dst)
    return out


def gunzip_sha256(path: Path) -> str:
    """sha256 of a gzip file's uncompressed content."""
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
