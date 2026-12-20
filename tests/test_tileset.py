from pathlib import Path

import pytest

from bench.data.tileset import (
    TilesetMismatchError,
    build_tileset_manifest,
    compare,
    verify_tileset,
)


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    (tmp_path / "tiles").mkdir()
    for name in ("c00_r00", "c01_r00"):
        (tmp_path / "tiles" / f"{name}.png").write_bytes(name.encode())
    (tmp_path / "tiles.geojson").write_text("{}")
    (tmp_path / "labels.geojson").write_text("{}")
    return tmp_path


def test_manifest_lists_every_file_with_hash(processed: Path) -> None:
    m = build_tileset_manifest(processed, {"gsd": 0.15})
    assert m["gsd"] == 0.15
    assert m["n_tiles"] == 2
    assert list(m["files"]) == [
        "tiles.geojson",
        "labels.geojson",
        "tiles/c00_r00.png",
        "tiles/c01_r00.png",
    ]
    assert all(len(h) == 64 for h in m["files"].values())


def test_verify_passes_on_identical_copy(processed: Path) -> None:
    verify_tileset(processed, build_tileset_manifest(processed, {}))


def test_verify_detects_changed_tile(processed: Path) -> None:
    m = build_tileset_manifest(processed, {})
    (processed / "tiles" / "c01_r00.png").write_bytes(b"different")
    with pytest.raises(TilesetMismatchError, match=r"1 changed \['tiles/c01_r00.png'\]"):
        verify_tileset(processed, m)


def test_verify_detects_missing_and_extra_tiles(processed: Path) -> None:
    m = build_tileset_manifest(processed, {})
    (processed / "tiles" / "c00_r00.png").unlink()
    (processed / "tiles" / "c09_r09.png").write_bytes(b"new")
    with pytest.raises(TilesetMismatchError, match=r"1 missing .*1 extra \['tiles/c09_r09.png'\]"):
        verify_tileset(processed, m)


def test_missing_index_raises(tmp_path: Path) -> None:
    (tmp_path / "tiles").mkdir()
    with pytest.raises(FileNotFoundError, match="run prepare first"):
        build_tileset_manifest(tmp_path, {})


def test_compare_empty_is_ok() -> None:
    compare({}, {})
