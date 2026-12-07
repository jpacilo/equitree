# Data

Everything under `data/` is git-ignored (≈ 4 GB). Each folder has one role:

| folder | contents | how it is produced |
|---|---|---|
| `raw/` | immutable inputs: downloads, human labels, **frozen** samples | copied once, never written by the pipeline (except first-time downloads) |
| `interim/<city>/` | per-city derived layers (H3 features, predictions) | scripts 01–13 |
| `processed/<city>/` | the analysis-ready table | script 14 |

## Raw inputs and provenance

| path | source | notes |
|---|---|---|
| `raw/boundaries/hdx/phl_admbnda_adm{3,4}_psa_namria_20231106.*` | [HDX COD-AB Philippines](https://data.humdata.org/dataset/cod-ab-phl) (PSA/NAMRIA, 2023-11-06) | city (ADM3) and barangay (ADM4) polygons; `SOURCE.yml` alongside |
| `raw/boundaries/gadm/gadm41_PHL_2.json.zip` | [GADM 4.1](https://gadm.org) level 2 | scale-out only (16 Metro Manila cities) |
| `raw/buildings/339_buildings.csv.gz` | [Google Open Buildings v3](https://sites.research.google/open-buildings/), tile 339 | 1.3 GB national tile; footprints + confidence |
| `raw/population/worldpop_50048.tif` | [WorldPop](https://hub.worldpop.org) 2020, 100 m, UN-adjusted (id 50048) | nodata −99999 |
| `raw/gee/<city>/viirs_ntl_2024.tif` | Earth Engine `NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG`, 2024 median `avg_rad`, 500 m | **frozen**: fetched Sep 2025 |
| `raw/gee/<city>/s2_ndvi_2024.tif` | Earth Engine `COPERNICUS/S2_SR_HARMONIZED`, 2024 median NDVI, 10 m | **frozen**: see the SCL-mask note in `docs/methodology.md` |
| `raw/osm/<city>/drive.graphml` | OpenStreetMap via osmnx (drive, simplified) | **frozen**: OSM changes daily |
| `raw/svi/<city>/svi_sites.parquet` | 5,936 random points ≥ 100 m apart on the drive network | **frozen**: original draw was unseeded |
| `raw/svi/<city>/svi_metadata.parquet` | Google Street View metadata API: pano id, **capture month**, location, status per site × heading | **frozen** (Sep 2025); legacy column names normalised by `equitree.svi.gsv.load_views` |
| `raw/streetview/<city>/PANO__<pano_id>__h<heading>.png` | Street View Static API, 640×640, fov 90, pitch 0 | 19,632 images (4,908 panoramas × 4) |
| `raw/labels/<city>/{train,test}/` | Roboflow export (12 Oct 2025, `u2ge/labelling-m6oqc` v1): SAM-assisted, human-checked binary vegetation masks; made by hand outside the pipeline; checked by `scripts/10_check_labels.py` | 776 train / 192 test views |
| `raw/labels/<city>/label_split.csv` | panorama → stratum → train/test | **frozen** final split (194 / 48 panoramas) |

**Frozen** means the step that made the file can be re-run (`--force`) but will
not reproduce it byte-for-byte (unseeded randomness, a changing upstream, or
manual work), so the published file is the input.

## Models (`models/`)

| file | what |
|---|---|
| `deeplabv3_mobilenetv3_best.pth` | champion GVI model (epoch 10, val mIoU 0.912); torch checkpoint with `model_state_dict` + `config` |
| `fcn_resnet50_best.pth` | runner-up deep model |
| `linear_svm.joblib` | pixel-wise SVM baseline (re-trainable in ~20 s) |
| `*.card.json` | `ModelCard` (pydantic) with config and test metrics: the numbers on the site |
