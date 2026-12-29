# Data dictionary — Phase 1

A row is one mapped grocery-related OpenStreetMap object, not a verified unique retail outlet.

| Column | Meaning |
|---|---|
| osm_key | Unique OSM type and ID; used to consolidate repeated objects from different extracts |
| osm_type / osm_id | OpenStreetMap node, way, relation and numeric identifier |
| latitude / longitude | WGS84 coordinate (decimal degrees) |
| geometry_method | mapped_point, way_bbox_center, or relation_bbox_center |
| name / brand_raw / operator | Original text fields from OSM |
| retailer / brand_basis | Heuristic classification and the matching source field (brand, name, operator or unmatched) |
| category | supermarket, convenience_grocery, specialist_food, food_vending, general_or_kiosk |
| basket_proxy | full_basket_proxy, limited_basket or uncertain; not verified assortment |
| shop / amenity / vending | Original OSM category and vending contents |
| opening_hours / access | Original tags, often empty; unknown is not closed or unrestricted |
| restricted_access | True if explicitly tagged private, no, or members |
| street / house_number / postcode / city | Address tags, often absent; no invented addresses |
| source_extracts | Region extract(s) containing the object, not a verified administrative assignment |
| duplicate_review | IDs of nearby same-name objects with a different geometry type and matching category (within 35m); not necessarily duplicate |
| osm_url | Direct OSM object link for manual validation |

## Interpretation

- Categories are mutually exclusive in this release. Food vending takes precedence where applicable.
- Vending is included only when food or drink contents are explicitly tagged. Untagged vending or unrecorded machines may exist.
- `general_or_kiosk` is uncertain and should not be a complete grocery alternative.
- Keep specialist food outlets separate when estimating whether a household can obtain a general basket.
- Geographic coordinates are not entrances. Road-network snapping should be checked in Phase 2.
- A missing name, address or opening hour is recorded as an empty field.
- Object IDs and classifications change over time; use the source date/checksum associated with each run.
