# DorfBayes — Phase 1: Grocery Retail Inventory

**Research project:** Bayesian spatial intelligence for rural grocery accessibility and optimal micro-store placement in Germany.

**Research direction:** Inspired by uncertainty-aware, multi-fidelity modelling and spatial validation, following the methodological direction explored in AeroBayes. Phase 1 focuses exclusively on data acquisition and quality auditing, not demand predictions or location recommendations.

## What this release contains

- A reproducible Python CLI supporting the Geofabrik Germany extract or all 16 state extracts.
- A real pilot inventory from Brandenburg, Mecklenburg-Vorpommern and Schleswig-Holstein (see the actual source manifest in `data/processed/quality_report.json`).
- CSV and GeoJSON suitable for QGIS, Python and spatial databases.
- Retailer and category counts, provenance, quality indicators and potential duplicate flags.
- Six core unit tests plus an extraction integration test.
- A pilot overview plot generated from the actual extracted data (not a basemap).

## Start on macOS or Linux

```bash
cd DorfBayes
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The delivered pilot dataset is ready to explore. To reproduce the pilot with the latest available OSM extracts:

```bash
python -m src.retail run --regions brandenburg mecklenburg-vorpommern schleswig-holstein
```

To scale to all German states (recommended: smaller individual extracts, processed serially):

```bash
python -m src.retail run --regions all-states --out data/nationwide
```

The full country extract is another option, requiring more memory for processing:

```bash
python -m src.retail run --regions germany --out data/nationwide
```

A nationwide run may download several gigabytes and take significant time; raw PBFs are not bundled in this release. A completed local extract is reused on future calls. Use `download` and `extract` separately if preferred. Do not delete old raw files if a precise historical snapshot is needed. “Latest” URLs update continuously: checksums and timestamps distinguish runs.

Visualisation (optional):

```bash
python -m pip install matplotlib
python -m src.plot_pilot --input data/processed/grocery_pois.csv --output docs/pilot_overview.png
```

## Outputs

| File | Purpose |
|---|---|
| data/processed/grocery_pois.csv | Analysis-ready POI inventory; coordinates in WGS84 |
| data/processed/grocery_pois.geojson | Spatial point features with attributes |
| data/processed/retailer_counts.csv | Retailer and access-type counts |
| data/processed/quality_report.json | Coverage, source manifest, row counts, data gaps |
| data/processed/DATA_LICENSE.txt | Required attribution |
| docs/data_dictionary.md | Fields and interpretation |
| docs/phase2_plan.md | Next research stage |

## Key limitations

- OSM is crowdsourced. An unmapped store must not be treated as proof that a village has no groceries.
- A map object is not necessarily a unique, verified physical business. Exact OSM identifiers are consolidated across extracts; nearby node/way/relation pairs with the same mapped name are flagged rather than automatically deleted.
- Chain labels are heuristic matches against mapped brand/name/operator tags, not official retailer-supplied inventories. ALDI and Netto variants remain unspecified when the data do not identify them. Generic local businesses are not presumed independent.
- Supermarkets proxy a full grocery basket; convenience, specialist shops and vending machines proxy partial access. Actual assortment, pricing, access and hours must be checked.
- For ways and multipolygon relations, coordinates are bounding-box centres, not verified entrances; a centre can fall outside an irregular footprint. Relations without assembled geometry may be missed.
- Extract-region membership is not an authoritative state boundary join. Extract borders can overlap. A national accessibility model should include nearby cross-border shops and road networks.
- No profitability, precise site viability, demand forecasts or recommended locations have been inferred at this stage.

## Data and licence

Data: © OpenStreetMap contributors. Source: Geofabrik downloads, https://download.geofabrik.de/europe/germany/. OSM data and the derived POI database remain under the Open Database License (ODbL), see https://www.openstreetmap.org/copyright. Retain attribution when using or sharing the data; observe the ODbL requirements when publicly using derived databases. Retailer names appear solely as mapped descriptive information.

Research context:
- Peter Zaspel, research on data, models and uncertainty: https://www.peter-zaspel.de/?page_id=1883
- Thünen Institute, dynamics of local supply in rural areas: https://www.thuenen.de/en/institutes/rural-studies/projects/dynamics-of-local-supply-in-rural-areas
- Destatis, Zensus 2022 population grids: https://www.destatis.de/DE/Themen/Gesellschaft-Umwelt/Bevoelkerung/Zensus2022/_inhalt.html

No affiliation with, or endorsement from, these organisations is claimed.
