"""Command-line entry point: `python -m bench.cli <command> --config <file>`."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from bench.config import DataConfig, ExperimentConfig, load_config

IMAGERY_MANIFEST = "imagery_tiles.json"
AOI_FILE = "aoi.geojson"
OUTLINES_MANIFEST = "outlines.json"


def cmd_manifest(args: argparse.Namespace) -> int:
    from bench.data.imagery import build_manifest, write_aoi

    cfg = load_config(args.config, DataConfig)
    out = cfg.manifests_dir / IMAGERY_MANIFEST
    if out.exists() and not args.force:
        raise FileExistsError(f"{out} exists; pass --force to rebuild it (changes the data hash)")
    manifest = build_manifest(cfg.imagery_collection, cfg.aoi_bounds, cfg.crs)
    cfg.manifests_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    write_aoi(cfg.manifests_dir / AOI_FILE, cfg.aoi_bounds, cfg.crs)
    print(f"Wrote {out} ({len(manifest['tiles'])} tiles) and {cfg.manifests_dir / AOI_FILE}")
    return 0


def cmd_verify_imagery(args: argparse.Namespace) -> int:
    from bench.data.imagery import live_checksums, verify_checksums

    cfg = load_config(args.config, DataConfig)
    manifest = json.loads((cfg.manifests_dir / IMAGERY_MANIFEST).read_text())
    verify_checksums(manifest, live_checksums(manifest))
    print(f"All {len(manifest['tiles'])} tiles match the manifest checksums")
    return 0


def cmd_outlines(args: argparse.Namespace) -> int:
    from bench.data.outlines import archive_snapshot, download_outlines, save_snapshot

    cfg = load_config(args.config, DataConfig)
    out = cfg.manifests_dir / OUTLINES_MANIFEST
    if out.exists() and not args.force:
        raise FileExistsError(f"{out} exists; pass --force to take a new snapshot")
    collection = download_outlines(cfg.outlines_layer, cfg.aoi_bounds, cfg.crs)
    entry = save_snapshot(collection, cfg.raw_dir, cfg.outlines_layer, cfg.aoi_bounds, cfg.crs)
    entry["archive_path"] = str(archive_snapshot(Path(entry["path"]), cfg.manifests_dir))
    out.write_text(json.dumps(entry, indent=1) + "\n")
    print(f"Wrote {entry['count']} outlines to {entry['path']} and {out}")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    import geopandas as gpd

    from bench.data.imagery import live_checksums, verify_checksums
    from bench.data.outlines import gunzip_sha256
    from bench.data.tiling import tile_grid, tile_study_area

    cfg = load_config(args.config, DataConfig)
    manifest = json.loads((cfg.manifests_dir / IMAGERY_MANIFEST).read_text())
    verify_checksums(manifest, live_checksums(manifest))

    outlines_entry = json.loads((cfg.manifests_dir / OUTLINES_MANIFEST).read_text())
    archive = Path(outlines_entry["archive_path"])
    if gunzip_sha256(archive) != outlines_entry["sha256"]:
        raise ValueError(f"{archive} does not match the sha256 in {OUTLINES_MANIFEST}")
    outlines = gpd.read_file(f"/vsigzip/{archive}")

    specs = tile_grid(cfg.aoi_bounds, cfg.tile_size, cfg.target_gsd)
    if args.limit:
        specs = specs[: args.limit]
    index, labels = tile_study_area(
        specs, manifest["tiles"], outlines, cfg.target_gsd, cfg.processed_dir, cfg.crs
    )
    index.to_file(cfg.processed_dir / "tiles.geojson", driver="GeoJSON")
    labels.to_file(cfg.processed_dir / "labels.geojson", driver="GeoJSON")
    print(
        f"Wrote {len(index)} tiles and {len(labels)} labels to {cfg.processed_dir} "
        f"({(index['valid_frac'] < 1).sum()} tiles with some missing imagery)"
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"train is not implemented yet (Tasks 5-7); config ok: {cfg.name}")


def cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"predict is not implemented yet (Tasks 5-7); config ok: {cfg.name}")


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"evaluate is not implemented yet (Task 4); config ok: {cfg.name}")


def cmd_report(args: argparse.Namespace) -> int:
    raise NotImplementedError("report is not implemented yet (Task 10)")


COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], int], str, bool]] = {
    # name: (handler, help text, needs --config)
    "manifest": (cmd_manifest, "List imagery tiles covering the study area, with checksums", True),
    "verify-imagery": (cmd_verify_imagery, "Check live imagery checksums match the manifest", True),
    "outlines": (cmd_outlines, "Download a dated snapshot of building outlines", True),
    "prepare": (cmd_prepare, "Tile imagery at the working GSD and clip labels to tiles", True),
    "train": (cmd_train, "Train a model for one experiment config", True),
    "predict": (cmd_predict, "Predict on test tiles and write COCO JSON", True),
    "evaluate": (cmd_evaluate, "Score predictions and write results/<run_id>/metrics.json", True),
    "report": (cmd_report, "Aggregate results/ into tables and figures", False),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (handler, help_text, needs_config) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        if needs_config:
            p.add_argument("--config", type=Path, required=True, help="Path to a YAML config")
        p.set_defaults(handler=handler)
    sub.choices["prepare"].add_argument(
        "--limit", type=int, default=0, help="Only the first N tiles (smoke test)"
    )
    for name in ("manifest", "outlines"):
        sub.choices[name].add_argument(
            "--force", action="store_true", help="Overwrite an existing manifest"
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
