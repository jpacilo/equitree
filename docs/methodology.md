# Methodology and reproducibility notes

This is the technical report methodology of the Equitree project.

## Pipeline

| step | script | key choices |
|---|---|---|
| grid | `01_build_h3_grid` | H3 r9 cells whose centroid falls in the PSA city polygon → **1,535 cells** |
| study grid | `02_add_buildings` | drop cells with no Open Buildings footprint at confidence ≥ 0.90 (water, parks, watershed), then cells with no 1-ring neighbour → **1,279 cells** |
| building density | `02_add_buildings` | 100 × Σ footprint area / cell area (EPSG:3857), **all** footprints (no confidence filter) |
| night lights | `03_add_nightlights` | Suomi NPP VIIRS DNB monthly composites (VCMCFG), 2024 median, negatives → 0; cell mean (all-touched); `ntl_log = log1p(mean)` |
| NDVI | `04_add_ndvi` | Sentinel-2 SR (harmonized) 2024 median NDVI, 10 m, keeping SCL classes 4, 5, 7 (vegetation, bare soils, unclassified); cell mean (all-touched) |
| population | `05_add_population` | WorldPop 2020 100 m; cell sum (pixel centres, no double counting) |
| SVI sites | `06`, `07` | random points ≥ 100 m apart on the OSM drive network → 5,936 sites |
| SVI | `08_fetch_svi` | metadata → latest panorama per site; 4 headings × 640×640 → 4,908 panoramas / 19,632 images, captured 2014-02 … 2025-05 (median 2024-02) |
| strata | `09_make_label_split` | per panorama: NTL quintile (log, p99-winsorised) × built-up bin (median split of high-confidence density) → 10 strata |
| labels | `09` | 5% of panoramas per stratum (seed 51) → 242 panoramas → 968 views labelled in Roboflow with SAM; 194/48 panorama train/test split |
| labelling (manual) | `10_check_labels` | outside the pipeline: Roboflow, SAM-assisted, human-checked masks (export v1, 12 Oct 2025); step 10 only checks the result: 968 binary 640×640 masks, 13.8% / 15.6% vegetation pixels (train / test) |
| models | `11`, `12` | DeepLabV3-MobileNetV3 (champion), FCN-ResNet50, linear SVM, Otsu; same views, same test set |
| GVI | `13_predict_gvi` | per view: vegetation pixels / all pixels; per panorama: pooled over its 4 headings |
| analysis table | `14_build_analysis_dataset` | panorama → cell via its query site; cell GVI = mean of panorama GVI; keep `pop_sum > 0` and `≥ 3` panoramas → **880 cells** |
| wealth index | `14` | PC1 of z-scored `ntl_log` and building density (oriented so higher = wealthier) |
| RQ1 | `15_rq1_concentration` | concentration curve of greenery × population ranked by wealth; `CI = 1 − 2·AUC` |
| RQ2 | `16_rq2_lisa` | bivariate local Moran's I (wealth, neighbours' z-greenery), H3 1-ring row-standardised weights, 999 permutations, α = 0.05 |

## Reproduction status (re-run in this repo vs the seed project)

| artefact | status |
|---|---|
| H3 grid, study grid, NTL, building density | identical (float precision) |
| NDVI | re-fetched with the SCL mask corrected (see Known issues 1); NDVI-based results below differ from the seed project |
| panorama → H3 mapping and strata (4,842 panoramas) | identical |
| labelling candidates (242 panoramas) | identical |
| Otsu / linear SVM test metrics | identical |
| DeepLabV3 / FCN test metrics | identical (mIoU 0.9264 / 0.9241, Dice 0.9611 / 0.9598) |
| GVI, 19,632 views | 99.2% pixel-identical; max \|ΔGVI\| 2·10⁻⁵ (batched MPS arithmetic) |
| GVI, 4,907 panoramas | max \|ΔGVI\| 5·10⁻⁶ |
| 880 cells, wealth index, quintiles | identical |
| city CI and exposure shares, GVI (−0.1285) | identical; NDVI now −0.1654 |
| 78 barangay CIs | identical (max \|ΔCI\| 2.5·10⁻⁷) |
| LISA: 875 cells, cluster label of every cell | identical for GVI; NDVI labels change with the corrected raster |

## Known issues (documented, not silently changed)

1. **Sentinel-2 cloud mask (resolved).** The seed code kept SCL classes 5, 6 and 8,
   one off from the ESA legend in the Earth Engine catalog (4 vegetation, 5 bare
   soils, 6 water, 7 unclassified, 8 cloud-medium), which dropped vegetation
   before the median composite. The raster is now fetched with classes 4, 5, 7
   (`ndvi.scl_keep`) and all NDVI results were re-run: city CI −0.1654, every
   bootstrap resample still negative.
2. **"Global Moran's I"** in the Equitree project was computed as the mean of the
   local I's. With row-standardised weights this equals the global bivariate
   Moran's I up to a factor (n−1)/n: esda `Moran_BV` gives −0.592 (NDVI, corrected raster) and
   −0.356 (GVI), p = 0.001. Both are reported (`mean_local_i`, `moran_bv_i`).
3. **"N = 1,482 street view points or 5,928 GSV panoramas"** (Equitree
   project) does not match the data used: 5,936 sites, 4,908 panoramas,
   19,632 images (4,842 panoramas inside the grid). "Train: 776 pano / Test: 192 pano" counts
   **views** (images); in panoramas it is 194 / 48.
4. **Barangay eligibility** counts study-grid cells (≥ 10 of the 1,279), but
   the barangay CI uses the analysis cells inside (populated, ≥ 3 panoramas),
   so some CIs rest on few cells. `rq1_barangay_ci.csv` reports `n_cells` for
   each.
5. **Building footprints that straddle cells** are counted with their full area
   in every cell they touch (the seed's convention, kept). Clipping to cells
   would be more exact.
6. **Panorama geolocation.** One panorama (a user-contributed photosphere)
   is 576 km from its query site and is dropped (`analysis.max_pano_lng`).
   Another (S-2849) is 4.9 km away and is kept, as in the Equitree project;
   a distance-based rule (e.g. > 250 m) would be more principled.
7. **Final label split** was re-derived once in a notebook whose row order is
   not recoverable, so the split is a frozen input. `09 --resplit` re-runs the
   same algorithm for comparison only.
8. **Linear SVM pixel sampling** fills the 200k-pixel budget greedily from the
   first training images (seed algorithm, kept so the baseline numbers
   reproduce).
9. **Wealth-index variance.** The Equitree project quoted "PC1 explains 63.3%"
   and "≈ 67%"; for the 880 analysis cells it is **61.0%**
   (loadings 0.707 / 0.707, by construction for two standardised inputs).
10. **Equitree project takeaway "pro-rich … 8.9% (NDVI) and 14.11% (GVI)"** is not
    reproducible from the analysis outputs: 9/78 (11.5%) and 12/78 (15.4%)
    barangays have CI > 0, holding 5.9% / 10.0% of the barangays' population.
    `results.json → rq1.barangay_summary` has the regenerated shares.
