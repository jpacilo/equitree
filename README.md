# 🌳 Equitree

**Measuring urban green equity at scale using satellite and street view imagery.**
Pilot: Quezon City, Metro Manila, Philippines.

Live website: https://huggingface.co/spaces/jpacilo/equitree

**Interactive write-up:** [`site/`](site/), a static page with the problem, the
method, the results and the caveats, with the maths of each measure worked
through in small interactive examples. Preview it with `make serve`.

> **RQ1.** How unequally is greenery exposure shared across wealth groups?
> **RQ2.** Where are green inequities spatially concentrated?

Greenery is measured from **above** (Sentinel-2 NDVI) and from the **street**
(Green View Index from a segmentation model run on 19,632 Google Street View
images), then compared with a wealth index across 880 H3 cells. The concentration
index answers RQ1 and bivariate LISA answers RQ2.

## Quick start

```bash
uv sync --all-extras          # .venv with core + ml + gee extras (uv only)
cp .env.example .env          # only needed to re-fetch Street View / log to W&B
make analysis                 # 14-17: tables, figures, results.json
make site                     # 18: site/data + every number quoted in site/index.html
make serve                    # the page at http://localhost:8000
make test
```

`make all` runs every step. Each script **skips when its outputs exist**
(`--force` / `FORCE=1` recomputes), and inputs that cannot be regenerated
exactly are kept as **frozen** raw data (see [`data/README.md`](data/README.md)).

## Pipeline

```
scripts/
  01_build_h3_grid.py           city + barangay bounds, 1,535 H3 r9 cells
  02_add_buildings.py           Open Buildings → study grid (1,279 cells) + building density
  03_add_nightlights.py         VIIRS 2024 → ntl_log                       (EE fetch if missing)
  04_add_ndvi.py                Sentinel-2 2024 → NDVI                     (EE fetch if missing)
  05_add_population.py          WorldPop 2020 → pop_sum
  06_fetch_street_network.py    OSM drive network                           (frozen)
  07_sample_svi_sites.py        5,936 sites ≥ 100 m apart                   (frozen)
  08_fetch_svi.py               GSV metadata + images, validated, coverage  (frozen)
  09_make_label_split.py        pano → H3, wealth strata, labelling sample
  ── manual: label the step-09 sample in Roboflow → data/raw/labels/<city>/ ──
  10_check_labels.py            validate the hand-made masks before training
  11_train_segmentation.py      --arch deeplabv3_mobilenetv3 | fcn_resnet50 [--evaluate-only]
  12_train_baselines.py         Otsu + linear SVM
  13_predict_gvi.py             GVI for every image → per panorama
  14_build_analysis_dataset.py  880-cell analysis table + PCA wealth index
  15_rq1_concentration.py       city / barangay concentration indices + figures
  16_rq2_lisa.py                bivariate LISA (NDVI, GVI) + maps
  17_export_results.py          reports/<city>/results.json
  18_export_site.py             site/data: cells, panoramas, boundaries, NDVI image, model
                                architecture, robustness checks (bootstrap, rank sensitivity,
                                two-sided and FDR-corrected LISA)
  site_claims.py                writes every number quoted in site/index.html (--check to verify)
  scaleout/01_metro_manila_bounds.py, 02_build_patch_grid.py   next phase (10 m patches, 16 cities)
```

Every script takes `--config configs/<city>.yaml`. The YAML is validated by
`equitree.config.Settings`, so a new city is a new YAML file.

## Package layout (`src/equitree/`)

| module | role |
|---|---|
| `config.py` | pydantic settings + `Paths` (every file location in one place) |
| `schemas/` | **data contracts** (pydantic): `svi.py` (`SVIView` with capture date, status and request parameters; `SVICoverage`), `segmentation.py` (`LabelRecord`, `SegmentationMetrics`, `ModelCard`, `ViewPrediction`, `PanoGVI`), `analysis.py` (`WealthIndexSummary`, `ConcentrationResult`, `LISAResult`, …, `StudyResults`) |
| `geo/` | boundaries, H3 helpers and spatial weights, raster zonal stats, Earth Engine exports |
| `features/` | buildings, night lights, NDVI, population → H3 |
| `svi/` | network sampling, Street View client, stratified label split |
| `segmentation/` | label checks, data loading, torchvision models, metrics, training loop, baselines, batch inference |
| `analysis/` | analysis table, wealth index, concentration index, bivariate LISA, robustness checks |
| `viz/` | figures (shared colours) |
| `scaleout/` | Metro Manila 10 m patch grid |

## Outputs

* `reports/PH1307404/results.json`: **the single source of truth** for every
  reported number (validated `StudyResults`), consumed by the site export
* `reports/PH1307404/tables/`: `rq1.json`, `rq1_barangay_ci.csv`, `rq2.json`, `rq2_lisa_cells.parquet`, `svi_coverage.json`, …
* `reports/PH1307404/figures/`: concentration curves (city + 78 barangays), LISA maps, Moran scatters, layer maps
* `models/*.card.json`: model cards for the four segmentation methods

## Site (`site/`)

A single static page (HTML, D3, deck.gl over MapLibre, KaTeX from CDNs), so it can be
hosted anywhere, including a static Hugging Face Space. It reads only `site/data/`
(about 1.4 MB, written by script 18):

| file | contents |
|---|---|
| `cells.json` | every H3 cell as columns: index, pipeline stage, inputs, wealth, LISA statistics and labels under two significance rules (two-sided and FDR), neighbour lists |
| `panos.json` | 4,907 panoramas: location, capture date, GVI (images are linked to Google Maps, not re-hosted) |
| `audits.json`, `streets/` | the four street-level audits: panorama strips and their predicted masks |
| `bounds.json` | simplified city and barangay boundaries with barangay indices |
| `ndvi.png` | the 20 m NDVI composite, masked to the city |
| `architecture.json` | DeepLabV3 + MobileNetV3 layer by layer, traced from the checkpoint |
| `scale.json` | the same grid over the 16 Metro Manila cities |
| `summary.json` | everything else the page quotes |

Cells travel as H3 indices and the browser rebuilds the hexagons, so no geometry is
shipped. At Metro Manila scale (tens of thousands of cells, 10 m patches) the export
should switch to GeoParquet / GeoArrow loaded in binary form.

`tests/test_site.py` checks the export against `results.json`, recomputes the city
CI and every local Moran statistic from the exported cells, and runs
`site_claims.py --check`, so the prose cannot drift from the data.

## Reproducibility

See [`docs/methodology.md`](docs/methodology.md) for the step-by-step method, what was
re-derived and verified against the original analysis.

## Authors

Joshua Paolo Acilo¹, Lois Anne Leal², Noel Jerome Borlongan², Rhandley Cajote¹
¹ AI Graduate Program, University of the Philippines Diliman · ² Philippine Space Agency
