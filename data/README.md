# Data

## Choice

| Field | Value |
|---|---|
| Target class | Buildings (single class) |
| Study area | Christchurch, 4 km × 3 km = 12.0 km²: NZTM 1567000–1571000 E, 5177500–5180500 N (`manifests/aoi.geojson`) |
| Imagery | LINZ Christchurch 0.075m Urban Aerial Photos (2020-2021), RGB, 162 COG tiles read remotely from `s3://nz-imagery/canterbury/christchurch_2020-2021_0.075m/rgb/2193/` (`manifests/imagery_tiles.json`) |
| Imagery capture dates | 2020-12-14 to 2021-02-11 |
| Imagery GSD | 0.075 m (confirmed from the GeoTIFF transform) |
| Imagery bands | 4 × uint8: RGB + alpha |
| Working resolution | **0.15 m**: 2 × 2 mean (rounded half up) of the lossless native 0.075 m pixels. COG overviews are not used (lossy WebP, resampling method unrecorded) |
| Tiles | 640 × 640 px (96 m), no overlap, laid from the study area's south-west corner; full tiles only: 41 × 31 = 1,271. The tile grid lines up exactly with the source pixel grid |
| Labels per tile | Outlines clipped to each tile, split into single polygons, fragments < 10 m² dropped |
| Labels | LINZ NZ Building Outlines (layer 101290), via LINZ's ArcGIS Online copy; snapshot taken 2026-12-16 (`manifests/outlines.json`); committed copy in `manifests/building_outlines_2026-12-16.geojson.gz`, read with `/vsigzip/` |
| Label count | 11,956 polygons intersecting the study area, all captured from the 2020-2021 imagery above |
| Label rules | Smallest outline is exactly 10.0 m², which suggests a 10 m² minimum capture size; outlines follow roof edges (checked visually on sample tiles in 2.3) |
| Original CRS | NZGD2000 / NZTM 2000 (EPSG:2193) for both imagery and outlines; no reprojection needed |
| Working CRS | EPSG:2193, metres |
| Source | [LINZ Data Service](https://data.linz.govt.nz/), [LINZ imagery on AWS](https://registry.opendata.aws/nz-imagery/) |
| Licence | CC BY 4.0 (imagery and outlines) |
| Attribution | "Sourced from the LINZ Data Service and licensed for reuse under the CC BY 4.0 licence." |

## Reproducing the data

```bash
python -m bench.cli manifest --config configs/data.yaml        # only if the manifest is missing; --force rebuilds it
python -m bench.cli verify-imagery --config configs/data.yaml  # raises if LINZ has reprocessed any tile
python -m bench.cli outlines --config configs/data.yaml        # new outlines snapshot; compare sha256 with manifests/outlines.json
```

## Why LINZ

Shortlist considered in issue #5:

| | LINZ imagery + building outlines | SpaceNet 2 | Inria Aerial Image Labeling |
|---|---|---|---|
| Platform | Aerial | Satellite (WorldView-3) | Aerial |
| GSD | ~0.075 m | ~0.3 m | 0.3 m |
| Labels | Vector polygons | Vector polygons | Raster masks only |
| Licence | CC BY 4.0 | CC BY-SA 4.0 | Research terms, test labels withheld |
| Spatial split | Free choice of blocks | Within each city | Within the 5 training cities |

- **Aerial, not satellite:** matches the aerial-imagery focus of the project.
- **Full control of region, CRS and split blocks:** fits the spatial-split and metric-CRS rules.
- **CC BY 4.0 on both layers:** figures can be shown in the report and portfolio with attribution.
- **0.075 m GSD:** boundary F1 and area error are meaningful, and manual digitising in QGIS is practical.
- **Trade-off:** more preparation work than a ready-made benchmark (download, clip, check alignment).

## Checks done in 2.2

- **Imagery year matches labels:** 99.8% of Christchurch outlines (100% inside the study area) were captured from the 2020-2021 imagery, so that capture is used instead of 2023.
- **Not a draft layer:** the collection metadata has `linz:lifecycle: completed`.
- **Snapshot quality:** 0 invalid or empty geometries; building area median 136 m², 95th percentile 719 m², max 33,806 m².
- **Alignment (2.3):** on sample tiles, outlines sit on roof edges within about one 0.15 m pixel, and tiles that span two source sheets show no seam.

## Tile dataset (2.3)

Built once on Colab (CPU runtime) with `notebooks/colab_prepare.ipynb`; stored as `MyDrive/aerial-seg-benchmark/processed.zip` (906 MB). `data/manifests/tileset.json` pins every file by sha256, plus the hashes of the imagery and outlines manifests it was built from. Check any copy with `python -m bench.cli verify-tiles --config configs/data.yaml --processed-dir <dir>`.

- **Reproducible:** re-running `prepare` reproduces identical bytes, and a tile rebuilt on macOS matched the Colab build exactly.
- **QA summary** (`results/data_qa/summary.json`): 1,271 tiles, 0 with missing imagery; 11,671 unique buildings (285 of 11,956 lost to the trimmed edge strips and < 10 m² fragments) as 14,847 label pieces, so about 1 in 4 buildings is cut by a tile edge; 126 tiles (9.9%) have no buildings, mostly Hagley Park; buildings per tile median 10, 95th percentile 28, max 36; buildings cover 24% of the area.
- **Overlays** (`results/data_qa/*.jpg`): outlines sit on roof edges. The busiest tile, `c31_r07`, shows the main label issue: dense infill with 2–3 clear missing labels among ~36 buildings (e.g. a house with patched roofs), unlabelled small sheds (allowed by LINZ's "may include garages and large sheds" rule), and one outline over tree canopy. Measuring these gaps is listed under "Next steps" in the [main README](../README.md).

## Layout

- `raw/`: building outline snapshots (git-ignored); imagery is read remotely, never stored here
- `processed/`: tiles + COCO annotations (git-ignored)
- `manifests/`: checksummed file lists and spatial split definitions (committed)
