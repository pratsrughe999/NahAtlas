"""DorfBayes Phase 1: Extract and audit existing grocery-access POIs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

BASE = "https://download.geofabrik.de/europe/germany/"
REGIONS = (
    "baden-wuerttemberg", "bayern", "berlin", "brandenburg", "bremen",
    "hamburg", "hessen", "mecklenburg-vorpommern", "niedersachsen",
    "nordrhein-westfalen", "rheinland-pfalz", "saarland", "sachsen",
    "sachsen-anhalt", "schleswig-holstein", "thueringen",
)
ATTRIBUTION = "© OpenStreetMap contributors"
LICENSE = "Open Database License (ODbL) 1.0 — https://www.openstreetmap.org/copyright"
CORE_SHOPS = {"supermarket", "convenience", "grocery"}
SPECIALIST = {"farm", "greengrocer", "bakery", "butcher", "deli", "food",
              "frozen_food", "health_food", "organic", "dairy", "cheese",
              "seafood", "fishmonger", "pastry", "bread", "beverages"}
OTHER_SHOPS = {"general", "kiosk"}
VENDING_FOOD = {"food", "groceries", "milk", "eggs", "bread", "vegetables", "fruit",
                "meat", "cheese", "potatoes", "farm_products", "dairy",
                "prepared_food", "snacks", "drinks", "water", "honey",
                "sausage", "ice_cream", "coffee", "beverages", "pasta",
                "regional_products", "sandwiches"}
FIELDS = [
    "osm_key", "osm_type", "osm_id", "latitude", "longitude", "geometry_method",
    "name", "brand_raw", "operator", "retailer", "brand_basis", "category", "basket_proxy",
    "shop", "amenity", "vending", "opening_hours", "access", "restricted_access",
    "street", "house_number", "postcode", "city", "source_extracts",
    "duplicate_review", "osm_url",
]

def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

# More specific formats must be matched before their parent brands. Matching is
# conservative and leaves ambiguity (e.g. unspecified ALDI or Netto) explicit.
BRANDS = [
    (r"\brewe\s*to\s*go\b", "REWE To Go"),
    (r"\brewe\s*center\b", "REWE Center"),
    (r"\bnahkauf(?:\s*box)?\b", "nahkauf"),
    (r"\btante\s*enso\b|\bmyenso\b", "Tante Enso"),
    (r"\baldi[ -]*nord\b", "ALDI Nord"),
    (r"\baldi[ -]*süd\b|\baldi[ -]*sued\b", "ALDI Süd"),
    (r"\bnetto[ -]*(?:marken[ -]*discount|markendiscount)\b", "Netto Marken-Discount"),
    (r"\bnetto[ -]*(?:mit hund|nord)\b", "Netto (with dog)"),
    (r"\b(?:edeka|e[ -]*center|e[ -]*aktiv[ -]*markt|e[ -]*neukauf)\b", "EDEKA"),
    (r"\brewe\b", "REWE"), (r"\blidl\b", "Lidl"),
    (r"\baldi\b", "ALDI (unspecified)"), (r"\bnetto\b", "Netto (unspecified)"),
    (r"\bpenny\b", "PENNY"), (r"\bkaufland\b", "Kaufland"),
    (r"\btegut\b", "tegut"), (r"\bteo\b", "teo"),
    (r"\b(?:norma)\b", "NORMA"), (r"\bglobus\b", "Globus"),
    (r"\b(?:famila)\b", "famila"), (r"\b(?:combi)\b", "Combi"),
    (r"\b(?:markant)\b", "Markant"), (r"\b(?:trinkgut)\b", "trinkgut"),
    (r"\b(?:alnatura)\b", "Alnatura"),
    (r"\b(?:denn[s’']?|denn's)\b.*\b(?:bio|biomarkt)\b", "denn's Biomarkt"),
    (r"\b(?:biocompany|bio\s*company)\b", "BIO COMPANY"),
    (r"\b(?:markt\s*treff)\b", "MarktTreff"),
    (r"\b(?:dorfladen|dorflädle)\b", "Village shop (generic label)"),
]
COMPILED = [(re.compile(p), name) for p, name in BRANDS]

def classify(tags: dict[str, str]):
    shop = tags.get("shop", "").lower()
    amenity = tags.get("amenity", "").lower()
    if not shop and amenity != "vending_machine":
        return None
    vending = {normalize(t) for t in tags.get("vending", "").split(";")} if amenity == "vending_machine" else set()
    if amenity == "vending_machine" and vending & VENDING_FOOD:
        return ("food_vending", "limited_basket")
    if shop == "supermarket":
        return ("supermarket", "full_basket_proxy")
    if shop in {"convenience", "grocery"}:
        return ("convenience_grocery", "limited_basket")
    if shop in SPECIALIST:
        return ("specialist_food", "limited_basket")
    if shop in OTHER_SHOPS:
        return ("general_or_kiosk", "uncertain")
    return None

def brand(tags: dict[str, str]):
    for key in ("brand", "name", "operator"):
        value = normalize(tags.get(key, ""))
        for pattern, retailer in COMPILED:
            if pattern.search(value):
                # Avoid treating a generic shop name or arbitrary operator as a
                # confirmed chain; brand_basis records the matched field.
                return retailer, key
    return ("Other / unclassified", "unmatched")

def make_row(kind, oid, tags, lat, lon, method, extract):
    cls = classify(tags)
    if not cls or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    retailer, basis = brand(tags)
    access = tags.get("access", "")
    return dict(zip(FIELDS, [
        f"{kind}/{oid}", kind, oid, round(lat, 7), round(lon, 7), method,
        tags.get("name", ""), tags.get("brand", ""), tags.get("operator", ""),
        retailer, basis, cls[0], cls[1], tags.get("shop", ""), tags.get("amenity", ""),
        tags.get("vending", ""), tags.get("opening_hours", ""), access,
        access in {"private", "no", "members"},
        tags.get("addr:street", ""), tags.get("addr:housenumber", ""),
        tags.get("addr:postcode", ""), tags.get("addr:city", ""), extract,
        "", f"https://www.openstreetmap.org/{kind}/{oid}",
    ]))

def center(coords):
    coords = list(coords)
    if not coords:
        return None
    return ((min(p[0] for p in coords) + max(p[0] for p in coords)) / 2,
            (min(p[1] for p in coords) + max(p[1] for p in coords)) / 2)

def extract_pbf(path, region):
    import osmium
    rows, missing = {}, Counter()
    def valid_coords(nodes):
        for n in nodes:
            if n.location.valid():
                yield n.location.lat, n.location.lon
    class Handler(osmium.SimpleHandler):
        def add(self, kind, oid, tags, pos, method):
            if pos is None:
                missing[kind] += 1
                return
            row = make_row(kind, oid, tags, *pos, method, region)
            if row:
                rows[row["osm_key"]] = row
        def node(self, n):
            tags = dict(n.tags)
            if classify(tags):
                pos = (n.location.lat, n.location.lon) if n.location.valid() else None
                self.add("node", n.id, tags, pos, "mapped_point")
        def way(self, w):
            tags = dict(w.tags)
            if classify(tags):
                self.add("way", w.id, tags, center(valid_coords(w.nodes)), "way_bbox_center")
        def area(self, a):
            if a.from_way():
                return
            tags = dict(a.tags)
            if classify(tags):
                coords = (p for ring in a.outer_rings() for p in valid_coords(ring))
                self.add("relation", a.orig_id(), tags, center(coords), "relation_bbox_center")
    h = Handler()
    pairs = [("shop", v) for v in sorted(CORE_SHOPS | SPECIALIST | OTHER_SHOPS)] + [("amenity", "vending_machine")]
    h.apply_file(str(path), locations=True, idx="flex_mem", filters=[osmium.filter.TagFilter(*pairs)])
    with osmium.io.Reader(str(path)) as reader:
        header = reader.header()
        timestamp = header.get("osmosis_replication_timestamp")
    info = {
        "extract": region,
        "file": path.name,
        "source_url": source_url(region),
        "replication_timestamp": timestamp,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "parsed_rows": len(rows),
        "matching_objects_missing_coordinates": dict(missing),
    }
    return list(rows.values()), info

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def source_url(region):
    if region == "germany":
        return BASE + "germany-latest.osm.pbf"
    if region not in REGIONS:
        raise ValueError(f"Unknown region: {region}")
    return BASE + region + "-latest.osm.pbf"

def download(region, raw):
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / f"{region}.osm.pbf"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using existing {dest}", flush=True)
        return
    part = dest.with_suffix(".pbf.part")
    request = urllib.request.Request(source_url(region), headers={"User-Agent": "DorfBayes/0.1 research data extraction"})
    with urllib.request.urlopen(request, timeout=600) as response, part.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024*1024)
        expected = response.headers.get("Content-Length")
        final_url = response.geturl()
    if expected and part.stat().st_size != int(expected):
        raise RuntimeError(f"Incomplete extract {region}: {part.stat().st_size} vs {expected}")
    part.replace(dest)
    (raw / f"{region}.source.json").write_text(json.dumps({"requested_url": source_url(region), "resolved_url": final_url}, indent=2))
    print(f"Downloaded {dest} ({dest.stat().st_size:,} bytes)", flush=True)

def merge_rows(lists):
    combined = {}
    for rows in lists:
        for row in rows:
            key = row["osm_key"]
            if key in combined:
                current = combined[key]
                current["source_extracts"] = ";".join(sorted(set(current["source_extracts"].split(";") + row["source_extracts"].split(";"))))
            else:
                combined[key] = row.copy()
    return sorted(combined.values(), key=lambda r: (r["osm_type"], r["osm_id"]))

def meters(a, b):
    dy = math.radians(b["latitude"] - a["latitude"])
    dx = math.radians(b["longitude"] - a["longitude"])
    q = math.sin(dy/2)**2 + math.cos(math.radians(a["latitude"])) * math.cos(math.radians(b["latitude"])) * math.sin(dx/2)**2
    return 6371000 * 2 * math.asin(min(1, math.sqrt(q)))

def flag_duplicates(rows, distance_m=35):
    """Flag candidate node/area duplicates; retain both for human review."""
    buckets = defaultdict(list)
    step = .001
    for r in rows:
        name = normalize(r["name"] or r["brand_raw"])
        if not name or r["category"] == "food_vending":
            continue
        grid = (math.floor(r["latitude"]/step), math.floor(r["longitude"]/step))
        buckets[(name, r["category"], *grid)].append(r)
    links = defaultdict(set)
    for (name, category, y, x), candidates in buckets.items():
        for a in candidates:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for b in buckets.get((name, category, y+dy, x+dx), []):
                        if a["osm_type"] != b["osm_type"] and meters(a,b) <= distance_m:
                            links[a["osm_key"]].add(b["osm_key"])
    for r in rows:
        r["duplicate_review"] = ";".join(sorted(links[r["osm_key"]]))
    return sum(bool(r["duplicate_review"]) for r in rows)

def write_outputs(rows, sources, out):
    out.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No grocery POIs extracted; refusing to produce an empty success report.")
    n_flags = flag_duplicates(rows)
    with (out/"grocery_pois.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    features = []
    for row in rows:
        features.append({"type":"Feature", "id":row["osm_key"],
                         "geometry":{"type":"Point","coordinates":[row["longitude"],row["latitude"]]},
                         "properties":{k:v for k,v in row.items() if k not in ("latitude","longitude")}})
    (out/"grocery_pois.geojson").write_text(json.dumps({"type":"FeatureCollection","attribution":ATTRIBUTION,"license":LICENSE,"features":features}, ensure_ascii=False), encoding="utf-8")
    counts = Counter((r["retailer"], r["category"]) for r in rows)
    with (out/"retailer_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["retailer","category","osm_poi_count"])
        w.writerows((brand, cat, count) for (brand,cat),count in counts.most_common())
    covered = {s["extract"] for s in sources}
    nationwide = "germany" in covered or set(REGIONS) <= covered
    qa = {
        "coverage": "nationwide_extract" if nationwide else "partial_extracts",
        "method": "OSM mapped POIs; counts are mapped objects, not verified unique businesses",
        "attribution": ATTRIBUTION, "license": LICENSE,
        "sources": sources, "poi_count": len(rows),
        "category_counts": dict(Counter(r["category"] for r in rows)),
        "retailer_counts": dict(Counter(r["retailer"] for r in rows).most_common()),
        "missing_name": sum(not r["name"] for r in rows),
        "missing_opening_hours": sum(not r["opening_hours"] for r in rows),
        "missing_postcode": sum(not r["postcode"] for r in rows),
        "restricted_access_tag": sum(r["restricted_access"] for r in rows),
        "potential_duplicate_rows": n_flags,
        "coordinate_methods": dict(Counter(r["geometry_method"] for r in rows)),
        "outside_coarse_germany_bbox": sum(not (47 <= r["latitude"] <= 56 and 5 <= r["longitude"] <= 16) for r in rows),
    }
    (out/"quality_report.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    (out/"DATA_LICENSE.txt").write_text(ATTRIBUTION+"\n"+LICENSE+"\n")
    print(json.dumps(qa, ensure_ascii=False, indent=2), flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["download","extract","run"])
    p.add_argument("--regions", nargs="+", default=["brandenburg"], choices=[*REGIONS, "germany", "all-states"])
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    a=p.parse_args()
    regions=list(dict.fromkeys(r for v in a.regions for r in (REGIONS if v=="all-states" else [v])))
    if a.command in {"download","run"}:
        for region in regions:
            download(region, a.raw)
    if a.command in {"extract","run"}:
        datasets=[]; sources=[]
        for region in regions:
            path=a.raw/f"{region}.osm.pbf"
            print(f"Extracting {region} from {path}...", flush=True)
            rows, source=extract_pbf(path,region)
            manifest=a.raw/f"{region}.source.json"
            if manifest.exists():
                source.update(json.loads(manifest.read_text()))
            datasets.append(rows); sources.append(source)
        write_outputs(merge_rows(datasets), sources, a.out)
if __name__ == "__main__":
    main()
