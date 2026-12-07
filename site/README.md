---
title: Equitree
emoji: 🌳
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Urban green equity from satellite and street view
---

# Equitree: Measuring urban green inequality at scale from satellite and street view imageries

An interactive write-up of the Equitree pilot in Quezon City, Philippines. Greenery is measured from above (Sentinel-2 NDVI) and from the street (a DeepLabV3 + MobileNetV3 model run on 19,632 Street View images), on a global H3 hexagon grid, and compared with a satellite-derived wealth proxy. A concentration index measures how unequally greenery is shared (RQ1), and bivariate local Moran's I maps where the gaps are (RQ2). The same pipeline can be re-run for any city; Quezon City is the pilot.

The page covers:

1. **The problem.** Why green equity matters, and why the source (satellite or street) changes the answer.
2. **The grid.** From city boundary to 880 analysis cells, with a map of every layer.
3. **Greenery.** NDVI and the Green View Index, the labelled sample, four segmentation methods compared, the network block by block, and an IoU / Dice playground.
4. **A proxy for wealth.** The two-input PCA index and what it does and does not measure.
5. **RQ1.** Lorenz and concentration curves, the concentration index worked through on a toy city, the real curves for the city and 78 barangays, and robustness checks (bootstrap, rank sensitivity, Erreygers, Gini).
6. **RQ2.** Bivariate LISA worked through for any cell you click, including a permutation test run in your browser, under three significance rules.
7. **Scaling up.** The same grid over Metro Manila.
8. **Limitations**, takeaways, glossary and references.

Every number in the prose is computed from the data files in `data/` and checked by the project's tests.

**Code:** https://github.com/jpacilo/equitree

## License

MIT. See [LICENSE](LICENSE).
