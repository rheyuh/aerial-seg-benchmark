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
TILESET_MANIFEST = "tileset.json"
QA_DIR = Path("results/data_qa")


def processed_dir(args: argparse.Namespace, cfg: DataConfig) -> Path:
    """--processed-dir overrides the config (e.g. local disk on Colab)."""
    return args.processed_dir or cfg.processed_dir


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
    from bench.data.tileset import build_tileset_manifest, compare
    from bench.data.tiling import tile_grid, tile_study_area
    from bench.tracking import file_sha256

    cfg = load_config(args.config, DataConfig)
    out_dir = processed_dir(args, cfg)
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
        specs, manifest["tiles"], outlines, cfg.target_gsd, out_dir, cfg.crs
    )
    index.to_file(out_dir / "tiles.geojson", driver="GeoJSON")
    labels.to_file(out_dir / "labels.geojson", driver="GeoJSON")
    print(
        f"Wrote {len(index)} tiles and {len(labels)} labels to {out_dir} "
        f"({(index['valid_frac'] < 1).sum()} tiles with some missing imagery)"
    )
    if args.limit:
        print("Smoke test (--limit): tile manifest not written")
        return 0

    tileset = build_tileset_manifest(
        out_dir,
        {
            "imagery_manifest_sha256": file_sha256(cfg.manifests_dir / IMAGERY_MANIFEST),
            "outlines_sha256": outlines_entry["sha256"],
            "target_gsd": cfg.target_gsd,
            "tile_size": cfg.tile_size,
            "aoi_bounds": list(cfg.aoi_bounds),
            "crs": cfg.crs,
        },
    )
    out = cfg.manifests_dir / TILESET_MANIFEST
    if out.exists() and not args.force:
        compare(json.loads(out.read_text())["files"], tileset["files"])
        print(f"All {tileset['n_tiles']} tiles match {out} exactly (reproduced)")
    else:
        out.write_text(json.dumps(tileset, indent=1) + "\n")
        print(f"Wrote {out}; commit it to version this tile set")
    return 0


def cmd_verify_tiles(args: argparse.Namespace) -> int:
    from bench.data.tileset import verify_tileset

    cfg = load_config(args.config, DataConfig)
    out_dir = processed_dir(args, cfg)
    manifest = json.loads((cfg.manifests_dir / TILESET_MANIFEST).read_text())
    verify_tileset(out_dir, manifest)
    print(f"All {manifest['n_tiles']} tiles in {out_dir} match {TILESET_MANIFEST}")
    return 0


def cmd_qa_tiles(args: argparse.Namespace) -> int:
    import geopandas as gpd

    from bench.data.qa import pick_sample, summarize, write_overlays

    cfg = load_config(args.config, DataConfig)
    out_dir = processed_dir(args, cfg)
    index = gpd.read_file(out_dir / "tiles.geojson")
    labels = gpd.read_file(out_dir / "labels.geojson")
    summary = summarize(index, labels)
    sample = pick_sample(index, args.sample, args.seed)
    summary["overlay_tiles"] = sample
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    paths = write_overlays(out_dir, index, labels, sample, cfg.target_gsd, args.out)
    print(f"Wrote {args.out / 'summary.json'} and {len(paths)} overlays")
    return 0


def cmd_export_yolo(args: argparse.Namespace) -> int:
    import geopandas as gpd

    from bench.data.yolo import export_yolo

    cfg = load_config(args.config, DataConfig)
    src = processed_dir(args, cfg)
    out = args.out or src / "yolo"
    index = gpd.read_file(src / "tiles.geojson")
    labels = gpd.read_file(src / "labels.geojson")
    counts = export_yolo(src, index, labels, cfg.splits, cfg.target_gsd, cfg.tile_size, out)
    for name, c in counts.items():
        print(f"{name:>5}: {c['tiles']:>4} tiles, {c['buildings']:>5} buildings")
    print(f"Wrote {out / 'dataset.yaml'}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from bench.models.yolo import fit

    cfg = load_config(args.config, ExperimentConfig)
    best = fit(cfg, args.dataset, args.runs_dir)
    print(f"Best checkpoint (chosen on val): {best}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"predict is not implemented yet (Tasks 5-7); config ok: {cfg.name}")


def cmd_evaluate(args: argparse.Namespace) -> int:
    from bench.models.yolo import evaluate
    from bench.tracking import git_state

    cfg = load_config(args.config, ExperimentConfig)
    out_dir = args.out or Path("results") / cfg.name
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; the test set is scored once per run")
    out_dir.mkdir(parents=True)
    path = evaluate(cfg, args.weights, args.dataset, out_dir)
    commit, dirty = git_state()
    result = json.loads(path.read_text())
    result.update({"git_commit": commit, "git_dirty": dirty})
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("mask", "box")}, indent=1))
    print(f"Wrote {path}")
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from bench.eval.figures import make_figures

    cfg = load_config(args.config, ExperimentConfig)
    data_cfg = load_config(args.data_config, DataConfig)
    out = args.out or Path("results") / cfg.name / "figures"
    summary = make_figures(
        args.weights,
        args.dataset,
        data_cfg.target_gsd,
        args.conf,
        cfg.params.get("imgsz", 640),
        args.large_m2,
        out,
    )
    for split, groups in summary["by_tile_type"].items():
        for name, g in groups.items():
            print(
                f"{split:>4} {name:>5}: {g['tiles']:>3} tiles ({g['share_of_tiles']:.0%}), "
                f"P {g['precision']:.3f} R {g['recall']:.3f} F1 {g['f1']:.3f}"
            )
    print(f"Examples: {summary['examples']}")
    print(f"Wrote {out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    raise NotImplementedError("report is not implemented yet (Task 10)")


COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], int], str, bool]] = {
    # name: (handler, help text, needs --config)
    "manifest": (cmd_manifest, "List imagery tiles covering the study area, with checksums", True),
    "verify-imagery": (cmd_verify_imagery, "Check live imagery checksums match the manifest", True),
    "outlines": (cmd_outlines, "Download a dated snapshot of building outlines", True),
    "prepare": (cmd_prepare, "Tile imagery at the working GSD and clip labels to tiles", True),
    "verify-tiles": (cmd_verify_tiles, "Check a tile dataset copy against tileset.json", True),
    "qa-tiles": (cmd_qa_tiles, "Write tile dataset QA summary and overlay images", True),
    "export-yolo": (cmd_export_yolo, "Split tiles by column and write a YOLO-seg dataset", True),
    "train": (cmd_train, "Train YOLO-seg for one experiment config", True),
    "predict": (cmd_predict, "Predict on test tiles and write COCO JSON", True),
    "evaluate": (cmd_evaluate, "Score a checkpoint once on the test split", True),
    "figures": (cmd_figures, "Per-tile scores by tile type and README example images", True),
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
    for name in ("manifest", "outlines", "prepare"):
        sub.choices[name].add_argument(
            "--force", action="store_true", help="Overwrite an existing manifest"
        )
    sub.choices["export-yolo"].add_argument(
        "--out", type=Path, default=None, help="Dataset folder (default: <processed-dir>/yolo)"
    )
    for name in ("train", "evaluate", "figures"):
        sub.choices[name].add_argument(
            "--dataset", type=Path, required=True, help="dataset.yaml written by export-yolo"
        )
    fig = sub.choices["figures"]
    fig.add_argument("--weights", type=Path, required=True, help="Checkpoint, e.g. best.pt")
    fig.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    fig.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    fig.add_argument(
        "--large-m2", type=float, default=300.0, help="Median building area for a 'large' tile"
    )
    fig.add_argument(
        "--out", type=Path, default=None, help="Default: results/<config name>/figures"
    )
    sub.choices["train"].add_argument(
        "--runs-dir", type=Path, required=True, help="Ultralytics project folder for the run"
    )
    sub.choices["evaluate"].add_argument(
        "--weights", type=Path, required=True, help="Checkpoint to score, e.g. best.pt"
    )
    sub.choices["evaluate"].add_argument(
        "--out", type=Path, default=None, help="Results folder (default: results/<config name>)"
    )
    for name in ("prepare", "verify-tiles", "qa-tiles", "export-yolo"):
        sub.choices[name].add_argument(
            "--processed-dir", type=Path, default=None, help="Override the config's processed_dir"
        )
    qa = sub.choices["qa-tiles"]
    qa.add_argument("--sample", type=int, default=6, help="Number of overlay images")
    qa.add_argument("--seed", type=int, default=0, help="Seed for picking overlay tiles")
    qa.add_argument("--out", type=Path, default=QA_DIR, help="Where to write the QA outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
