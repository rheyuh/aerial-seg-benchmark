# Data

## Choice

| Field | Value |
|---|---|
| Target class | Buildings (single class) |
| Imagery | LINZ urban aerial photos, 0.075 m (area and year: TBD in 2.2) |
| Labels | LINZ NZ Building Outlines (layer 101290) |
| Source | [LINZ Data Service](https://data.linz.govt.nz/) |
| Licence | CC BY 4.0 (imagery and outlines) |
| Attribution | "Sourced from the LINZ Data Service and licensed for reuse under the CC BY 4.0 licence." |
| GSD (m/px) | 0.075 (confirm per layer; some layers list a different GSD in metadata) |
| Capture date | TBD in 2.2 |
| Working CRS | NZGD2000 / NZTM 2000 (EPSG:2193), metres |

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

## Known risks to check in 2.2

- Building outlines are captured from a specific imagery year; use imagery from the same capture so new or demolished buildings don't show up as label errors.
- Some 0.075 m layers are still marked draft; avoid those.
- Outlines may trace roofs or footprints; check alignment against the chosen imagery.

## Layout

- `raw/`: untouched downloads (git-ignored)
- `processed/`: tiles + COCO annotations (git-ignored)
- `manifests/`: checksummed file lists and spatial split definitions (committed)
