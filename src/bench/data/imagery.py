"""Remote imagery manifest: which COG tiles cover the study area, pinned by STAC checksum.

Imagery is never downloaded in bulk. The manifest records each tile's s3:// URL and the
`file:checksum` from its STAC item, so a later reprocessing by the provider is detected.
"""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import box

Bounds = tuple[float, float, float, float]


class ChecksumMismatchError(RuntimeError):
    """Live STAC checksums no longer match the manifest."""


@dataclass(frozen=True)
class TileRecord:
    id: str
    href: str  # s3:// URL of the COG
    checksum: str  # STAC file:checksum (multihash, hex)
    bounds: Bounds  # in the manifest CRS


def fetch_json(url: str, retries: int = 5) -> dict[str, Any]:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return json.load(resp)
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def item_urls(collection: dict[str, Any], collection_url: str) -> list[str]:
    return [
        urljoin(collection_url, ln["href"]) for ln in collection["links"] if ln["rel"] == "item"
    ]


def fetch_items(urls: list[str], workers: int = 8) -> list[dict[str, Any]]:
    # More than ~8 parallel connections triggers TLS errors from S3.
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fetch_json, urls))


def https_to_s3(url: str) -> str:
    """https://<bucket>.s3.<region>.amazonaws.com/<key> -> s3://<bucket>/<key>."""
    parsed = urlparse(url)
    host = parsed.netloc
    if parsed.scheme != "https" or ".s3." not in host or not host.endswith(".amazonaws.com"):
        raise ValueError(f"Not a virtual-hosted S3 https URL: {url}")
    return f"s3://{host.split('.s3.')[0]}{parsed.path}"


def tile_record(item: dict[str, Any], item_url: str, crs: str) -> TileRecord:
    asset = item["assets"]["visual"]
    lon0, lat0, lon1, lat1 = item["bbox"]
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    bounds = to_crs.transform_bounds(lon0, lat0, lon1, lat1)
    return TileRecord(
        id=item["id"],
        href=https_to_s3(urljoin(item_url, asset["href"])),
        checksum=asset["file:checksum"],
        bounds=tuple(round(v, 2) for v in bounds),  # type: ignore[arg-type]
    )


def overlaps(a: Bounds, b: Bounds) -> bool:
    """True if two boxes share area (touching edges do not count)."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def select_tiles(tiles: list[TileRecord], aoi: Bounds) -> list[TileRecord]:
    selected = sorted((t for t in tiles if overlaps(t.bounds, aoi)), key=lambda t: t.id)
    if not selected:
        raise ValueError(f"No imagery tiles overlap the study area {aoi}")
    return selected


def build_manifest(collection_url: str, aoi: Bounds, crs: str) -> dict[str, Any]:
    collection = fetch_json(collection_url)
    urls = item_urls(collection, collection_url)
    tiles = [tile_record(it, url, crs) for it, url in zip(fetch_items(urls), urls, strict=True)]
    selected = select_tiles(tiles, aoi)
    return {
        "collection": collection_url,
        "collection_title": collection.get("title"),
        "license": collection.get("license"),
        "temporal_extent": collection["extent"]["temporal"]["interval"][0],
        "crs": crs,
        "aoi_bounds": list(aoi),
        "tiles": [asdict(t) for t in selected],
    }


def write_aoi(path: Path, aoi: Bounds, crs: str) -> None:
    gpd.GeoDataFrame({"name": ["study_area"]}, geometry=[box(*aoi)], crs=crs).to_file(
        path, driver="GeoJSON"
    )


def verify_checksums(manifest: dict[str, Any], live: dict[str, str]) -> None:
    """Raise if any manifest tile is missing from `live` or has a different checksum."""
    expected = {t["id"]: t["checksum"] for t in manifest["tiles"]}
    missing = sorted(expected.keys() - live.keys())
    changed = sorted(k for k in expected.keys() & live.keys() if expected[k] != live[k])
    if missing or changed:
        raise ChecksumMismatchError(
            f"{len(changed)} tile(s) changed {changed[:5]}, {len(missing)} missing {missing[:5]}. "
            "The provider may have reprocessed the imagery; results are no longer comparable."
        )


def live_checksums(manifest: dict[str, Any]) -> dict[str, str]:
    """Fetch the current STAC checksum for every tile in the manifest."""
    collection_url = manifest["collection"]
    urls = [urljoin(collection_url, f"./{t['id']}.json") for t in manifest["tiles"]]
    return {it["id"]: it["assets"]["visual"]["file:checksum"] for it in fetch_items(urls)}
