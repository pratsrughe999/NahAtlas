# Phase 1 pilot results — 29 December 2026

OSM snapshots: 28 December 2026, 21:21:02 UTC (as reported in PBF headers).

| Source extract | Mapped records before cross-extract reconciliation |
|---|---:|
| Brandenburg | 9,191 |
| Mecklenburg-Vorpommern | 2,830 |
| Schleswig-Holstein | 4,732 |
| Total before reconciliation | 16,753 |
| Distinct OSM type/ID after reconciliation | 16,736 |

The extracts overlap slightly; 17 repeated OSM objects were consolidated using the exact OSM type and ID. The extract counts are not authoritative state-level business statistics.

| Category | Objects |
|---|---:|
| Supermarket | 4,677 |
| Convenience / grocery | 2,123 |
| Specialist food | 7,616 |
| General store / kiosk | 1,546 |
| Food and drink vending | 774 |
| Total | 16,736 |

Data quality checks:
- All output IDs are unique and CSV and GeoJSON coordinates/IDs agree.
- All extracted points are within a coarse bounding box around Germany; this is not exact boundary verification.
- 39 records are flagged for possible duplicate review (not removed).
- 1,538 have no mapped name; 5,500 have no opening-hours tag; 7,227 have no postcode tag.
- 4 are explicitly tagged as restricted access. Do not presume that an absent access tag verifies public accessibility.
- Seven automated tests pass, including actual OSM-format extraction of a node, way and multipolygon relation.

The pilot demonstrates data acquisition and preparation, not a verified commercial store census. Remaining federal states must be processed and verified before a national claim. Locations for new stores cannot yet be chosen: population, access, supply quality and demand are missing.

Attribution: © OpenStreetMap contributors, ODbL 1.0. Data extracts via Geofabrik.
