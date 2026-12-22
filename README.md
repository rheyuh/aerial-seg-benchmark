# Mapping Christchurch buildings from aerial imagery with YOLO

**Question:** how well does a small, off-the-shelf segmentation model, fine-tuned once on public data, outline buildings in an area of Christchurch it has never seen? And when it fails, why?

**Answer, in short:** on a held-out eastern block, the model reaches a mask mAP50 of **0.77** and F1 of **0.74** after 19 minutes of training on a free Colab GPU. Most outlines are good. The errors come mostly from roofs that touch each other. On the test block it makes about as many mistakes per tile as on validation, but the test tiles hold fewer buildings, so each mistake costs more of the score.

## Data

- **Imagery:** [LINZ Christchurch 0.075 m Urban Aerial Photos (2020–2021)](https://data.linz.govt.nz/), read remotely from the public LINZ S3 bucket. Each source file is checked against its published checksum.
- **Labels:** [LINZ NZ Building Outlines](https://data.linz.govt.nz/layer/101290-nz-building-outlines/). Both datasets are CC BY 4.0.
- **Tiles:** 0.15 m pixels (a 2 × 2 average of the native pixels). 1,271 tiles of 640 × 640 px (96 m × 96 m), covering about 11.7 km² in NZTM (EPSG:2193). The tiles contain 11,671 buildings, split into 14,847 label pieces because about 1 in 4 buildings is cut by a tile edge. See [`data/README.md`](data/README.md) for the full QA.
- **Spatial split by tile column, west to east:** train = columns 0–26 (837 tiles), val = 27–32 (186 tiles), test = 33–40 (248 tiles). The test block was used once, for the final evaluation.

## Method

- **Model:** Ultralytics `yolo11n-seg` (2.9 M parameters), pretrained on COCO and fine-tuned to detect a single class, `building`.
- **Training:** 30 epochs (early stopping with patience 10), image size 640, batch 16, seed 0, with vertical flips added to the default augmentations. Settings are in [`configs/yolo.yaml`](configs/yolo.yaml). Training took 18.6 min on a Colab T4.
- **Evaluation:** `model.val(split="test")` for the headline metrics. A per-tile analysis ([`src/bench/eval/`](src/bench/eval/)) matches each prediction to at most one LINZ outline (mask IoU ≥ 0.5, confidence ≥ 0.25) and groups tiles by the median size of their buildings: **house tiles** (median < 300 m²), **large-building tiles** (≥ 300 m², mostly commercial and industrial) and **empty tiles**.
- **Pipeline:** `prepare` → `export-yolo` → `train` → `evaluate` → `figures`, all subcommands of `python -m bench.cli`. The notebooks [`colab_prepare.ipynb`](notebooks/colab_prepare.ipynb) and [`colab_train.ipynb`](notebooks/colab_train.ipynb) only call these commands.

## Results

| Masks | mAP50 | mAP50-95 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Val (Ultralytics, final epoch) | 0.881 | 0.465 | 0.854 | 0.806 | 0.830 |
| **Test (held out, used once)** | **0.774** | **0.395** | **0.770** | **0.706** | **0.737** |

Box mAP50 on test is 0.785. Inference takes about 15 ms per tile on a T4, roughly 2 s per km². Full numbers are in [`metrics.json`](results/yolo11n-seg-full/metrics.json). The training curves are in [`results.svg`](results/yolo11n-seg-full/results.svg).

Green outlines are correct predictions, red outlines are predictions with no matching LINZ outline, and yellow outlines are LINZ outlines the model missed.

| Good: new-build housing (`c33_r06`) | Good: commercial block (`c33_r19`) |
|---|---|
| ![Housing tile with all outlines correct](results/yolo11n-seg-full/figures/good_small_c33_r06.jpg) | ![Commercial tile, mostly correct](results/yolo11n-seg-full/figures/good_large_c33_r19.jpg) |
| **Missed: a row of joined shop units (`c39_r29`)** | **False positives: older suburb (`c33_r04`)** |
| ![Retail strip where LINZ splits units and the model merges them](results/yolo11n-seg-full/figures/missed_c39_r29.jpg) | ![Suburban tile with unlabelled sheds and differently split roofs](results/yolo11n-seg-full/figures/false_positive_c33_r04.jpg) |

- **`c33_r06`:** separate roofs on clear ground. The outlines follow the roof edges closely.
- **`c33_r19`:** large roofs are found and outlined well. One warehouse is split into pieces differently from LINZ.
- **`c39_r29`:** the worst test tile (F1 0.21). LINZ draws every shop unit as its own polygon, while the model draws one outline around the whole row. One mostly correct outline therefore counts as 1 false positive and more than a dozen misses.
- **`c33_r04`:** some red outlines are garden sheds that LINZ leaves out, so they may be real buildings. Others cover the same roofs as yellow outlines, but group them differently. One is a tree.

## Why is test lower than val?

My first guess was that the test block has more large industrial buildings, which are harder. The per-tile numbers ([`by_tile_type.json`](results/yolo11n-seg-full/figures/by_tile_type.json), [`per_tile.csv`](results/yolo11n-seg-full/figures/per_tile.csv)) only partly support this:

| Per-tile analysis (conf 0.25) | Val | Test |
|---|---|---|
| F1, all tiles | 0.791 | 0.711 |
| F1, house tiles | 0.811 | 0.743 |
| F1, large-building tiles | 0.553 | 0.592 |
| Share of large-building tiles | 19% | 36% |
| **Errors per tile, house tiles (FP + FN)** | **6.1** | **6.2** |
| **Buildings per house tile** | **15.9** | **12.0** |

- **Large buildings are hard:** large-building tiles score 0.15–0.26 F1 below house tiles, and the test block has nearly twice as many of them.
- **But that isn't the main cause.** House tiles alone drop from 0.81 to 0.74, which is almost the whole gap. If test had val's mix of tiles, its F1 would still be about 0.72.
- **What does explain it:** the model makes about 6 mistakes per house tile in both blocks. Eastern house tiles hold fewer, larger houses (median 133 m² vs 103 m²), so the same number of mistakes is a bigger share of the buildings and F1 falls. The model is no worse in the east, but there are fewer buildings per tile to average its mistakes over.
- **The mistakes that remain** are mostly about how roofs are divided up. Terraces, shop rows and large roofs that LINZ splits into pieces get merged by the model (or the reverse), and these errors don't depend on area. Small sheds missing from LINZ add false positives.

## Limitations

- **One training run, one seed, no confidence intervals.** Differences of about 0.02 between the groups above could be noise.
- **Labels are not ground truth.** LINZ misses some sheds and a few houses, so some "false positives" are real buildings. LINZ also splits joined buildings in its own way, and the model is penalised for disagreeing.
- **Tile edges cut about 1 in 4 buildings.** Partly visible buildings are scored as separate pieces, and the model only sees one tile at a time.
- **Holes are filled.** YOLO polygons can't store courtyards, so outlines with interior rings lose them.
- **"House" vs "large-building" tiles is a stand-in based on building size, not real land use.** `c39_r29` counts as a house tile because its shop units are small.
- **Two sets of numbers.** Headline metrics use Ultralytics' best-F1 confidence; the per-tile analysis uses a fixed confidence of 0.25. They agree closely (test F1 0.737 vs 0.711).
- **One area and one year.** Results may not carry over to other cities, seasons or image resolutions.

## Next steps

- **Measure the label gaps:** hand-digitise a small benchmark in QGIS and check LINZ labels, to tell real false positives from missing labels.
- **Score in metres, not by match counts:** compare building area or boundary distance across the whole AOI, which is less sensitive to how roofs are split. Export predictions as a GeoPackage for GIS use.
- **Tile with overlap** and merge predictions across tile edges.
- **Compare models:** SAM prompted with YOLO boxes, Mask R-CNN and U-Net, on the same split. Also a label-budget sweep and several seeds with bootstrap CIs.
- **Break down results by real land use** (zoning layers) instead of building size, and add a LiDAR height filter to remove trees and cars.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Then run `notebooks/colab_prepare.ipynb` on a CPU runtime and `notebooks/colab_train.ipynb` on a T4 GPU runtime. Results are in [`results/yolo11n-seg-full/`](results/yolo11n-seg-full/).

Imagery and building outlines © [Toitū Te Whenua LINZ](https://www.linz.govt.nz/), CC BY 4.0.
