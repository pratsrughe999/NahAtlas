# DorfBayes next research phase

1. Complete coverage of all 16 German states using the Phase 1 extractor; retain exact snapshot manifest.
2. Validate retail chain data against official locations where permitted, sample ambiguous and apparently store-free villages, and quantify mapping incompleteness. Distinguish full grocery alternatives from partial/fallback sources.
3. Ingest Zensus 2022 population and age-distribution grids. Use the official 1 km grid for nationwide screening and 100 m cells for candidate refinement; record census date and geospatial reference system. Add BKG municipality boundary data and a rural/urban classification.
4. Join demand cells to nearest relevant existing outlets. Use metric coordinates (e.g. EPSG:3035) for the low-fidelity straight-line distance baseline. Include cross-border alternatives near national borders.
5. Derive realistic higher-fidelity travel times from road/walk networks; evaluate access for residents with and without cars. Test multiple time thresholds (not arbitrary single threshold).
6. Develop an accessibility-gap baseline and candidate catchments. Treat mapping uncertainty and verified business demand separately; population and distance are accessibility proxies, not observed sales.
7. Only after ground-truth data collection, compare simple baseline, single-fidelity spatial and multi-fidelity Bayesian models; perform geographic cross-validation. Assess predictive performance, coverage and interval calibration.
8. Optimise new-site selection under cost/service constraints, accounting for catchment overlap; report uncertainty. Validate actual parcels, utilities, permissions, local demand and logistics before any installation.

Potential data sources: Destatis Zensus grid, BKG administrative boundaries, Geofabrik OSM roads, retailers' official directories when available under appropriate terms, local surveys and partner sales/footfall data.
