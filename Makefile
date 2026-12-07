# Equitree pipeline. Every step is idempotent: it skips when its outputs exist
# (pass FORCE=1 to recompute). Steps marked "frozen" read inputs kept in data/raw.
UV  := uv run
CFG := configs/quezon_city.yaml
F   := $(if $(FORCE),--force,)

.PHONY: setup features svi labels models gvi analysis site serve test lint all scaleout

setup:          ## create .venv with every extra
	uv sync --all-extras

features:       ## 01-05: H3 grid, buildings, night lights, NDVI, population
	$(UV) scripts/01_build_h3_grid.py --config $(CFG) $(F)
	$(UV) scripts/02_add_buildings.py --config $(CFG) $(F)
	$(UV) scripts/03_add_nightlights.py --config $(CFG) $(F)
	$(UV) scripts/04_add_ndvi.py --config $(CFG) $(F)
	$(UV) scripts/05_add_population.py --config $(CFG) $(F)

svi:            ## 06-09: street network, sites, SVI (frozen), label split
	$(UV) scripts/06_fetch_street_network.py --config $(CFG)
	$(UV) scripts/07_sample_svi_sites.py --config $(CFG)
	$(UV) scripts/08_fetch_svi.py --config $(CFG)
	$(UV) scripts/09_make_label_split.py --config $(CFG)

labels:         ## 10: manual labelling gap (Roboflow) -- checks the hand-made masks before training
	$(UV) scripts/10_check_labels.py --config $(CFG)

models:         ## 11-12: score the champion + FCN checkpoints, train baselines (add RETRAIN=1 to retrain)
	$(UV) scripts/11_train_segmentation.py --arch deeplabv3_mobilenetv3 $(if $(RETRAIN),--force,--evaluate-only)
	$(UV) scripts/11_train_segmentation.py --arch fcn_resnet50 --batch-size 8 --accumulation-steps 2 $(if $(RETRAIN),--force,--evaluate-only)
	$(UV) scripts/12_train_baselines.py $(F)

gvi:            ## 13: GVI inference over all street-view images (~15 min on Apple MPS)
	$(UV) scripts/13_predict_gvi.py --config $(CFG) $(F)

analysis:       ## 14-17: analysis table, RQ1, RQ2, results.json
	$(UV) scripts/14_build_analysis_dataset.py --config $(CFG) $(F)
	$(UV) scripts/15_rq1_concentration.py --config $(CFG)
	$(UV) scripts/16_rq2_lisa.py --config $(CFG)
	$(UV) scripts/17_export_results.py --config $(CFG)

site:           ## 18: export site/data, then write every quoted number into site/index.html
	$(UV) scripts/18_export_site.py --config $(CFG)
	$(UV) scripts/site_claims.py

serve:          ## preview the static site at http://localhost:8000
	cd site && python3 -m http.server 8000 --bind 127.0.0.1

all: features svi labels models gvi analysis site

scaleout:       ## Metro Manila 10 m patch grids (work in progress)
	$(UV) scripts/scaleout/01_metro_manila_bounds.py
	$(UV) scripts/scaleout/02_build_patch_grid.py

test:
	$(UV) pytest

lint:
	$(UV) ruff check src scripts tests
	$(UV) ruff format --check src scripts tests
