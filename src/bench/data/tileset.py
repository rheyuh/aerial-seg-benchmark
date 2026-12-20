"""Versioned tile dataset: a manifest of sha256 hashes for every file `prepare` writes.

Tiles are generated once (on Colab) and stored as a copy in Google Drive. The manifest is
committed, so any copy can be checked against it and every training run can name the exact
tile set it used.
"""

from pathlib import Path
from typing import Any

from bench.tracking import file_sha256


class TilesetMismatchError(RuntimeError):
    """A tile dataset on disk does not match its committed manifest."""


def dataset_files(processed_dir: Path) -> list[Path]:
    """Files that make up the tile dataset, as paths relative to processed_dir, sorted."""
    files = [Path("tiles.geojson"), Path("labels.geojson")]
    files += sorted(p.relative_to(processed_dir) for p in (processed_dir / "tiles").glob("*.png"))
    missing = [f for f in files[:2] if not (processed_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {processed_dir}; run prepare first")
    return files


def build_tileset_manifest(processed_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    files = dataset_files(processed_dir)
    return {
        **metadata,
        "n_tiles": sum(1 for f in files if f.suffix == ".png"),
        "files": {str(f): file_sha256(processed_dir / f) for f in files},
    }


def compare(expected: dict[str, str], actual: dict[str, str]) -> None:
    """Raise if files are missing, extra or changed relative to the manifest."""
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    if missing or extra or changed:
        raise TilesetMismatchError(
            f"{len(changed)} changed {changed[:5]}, {len(missing)} missing {missing[:5]}, "
            f"{len(extra)} extra {extra[:5]}"
        )


def verify_tileset(processed_dir: Path, manifest: dict[str, Any]) -> None:
    actual = {str(f): file_sha256(processed_dir / f) for f in dataset_files(processed_dir)}
    compare(manifest["files"], actual)
