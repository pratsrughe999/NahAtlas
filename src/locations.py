"""DorfBayes Phase 2B: named settlement anchors and greedy catchment screening.

Run from the project root: python -m src.locations
Produces provisional geographic opportunities, not verified store sites.
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd
import osmium
from pyproj import Transformer
from scipy.spatial import cKDTree

if __package__:
    from .accessibility import load_pois
else:
    from accessibility import load_pois

PLACE_TYPES = {"village", "hamlet", "town"}

def source_identity(report):
    return sorted(
        [{"extract": s["extract"], "sha256": s.get("sha256"),
          "size_bytes": s["size_bytes"], "replication_timestamp": s.get("replication_timestamp")}
         for s in report["sources"]],
        key=lambda s: s["extract"])

def extract_settlements(raw_dir: Path, sources: list[dict]) -> pd.DataFrame:
    anchors = {}
    for source in sources:
        region = source["extract"]
        path = raw_dir / f"{region}.osm.pbf"
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw extract: {path}. Retain or restore the Phase 1 PBFs.")
        if path.stat().st_size != source["size_bytes"]:
            raise ValueError(f"Raw extract size has changed: {path}")
        with osmium.io.Reader(str(path)) as reader:
            stamp = reader.header().get("osmosis_replication_timestamp")
        if source["replication_timestamp"] and stamp != source["replication_timestamp"]:
            raise ValueError(f"Raw extract timestamp has changed: {path}")
        print(f"Extracting settlement names from {region}...", flush=True)

        class Handler(osmium.SimpleHandler):
            def node(self, node):
                place = node.tags.get("place", "")
                name = node.tags.get("name", "").strip()
                if place not in PLACE_TYPES or not name or not node.location.valid():
                    return
                lat, lon = node.location.lat, node.location.lon
                if not (47 <= lat <= 56 and 5 <= lon <= 16):
                    return
                oid = int(node.id)
                if oid in anchors:
                    anchors[oid]["source_extracts"].add(region)
                else:
                    anchors[oid] = {
                        "settlement_osm_id": oid, "settlement_name": name, "place_type": place,
                        "latitude": lat, "longitude": lon, "source_extracts": {region},
                        "osm_url": f"https://www.openstreetmap.org/node/{oid}"
                    }

        Handler().apply_file(str(path), filters=[
            osmium.filter.TagFilter(*[("place", p) for p in sorted(PLACE_TYPES)])
        ])
    if not anchors:
        raise RuntimeError("No named settlement nodes were extracted.")
    rows = list(anchors.values())
    for row in rows:
        row["source_extracts"] = ";".join(sorted(row["source_extracts"]))
    return pd.DataFrame(rows).sort_values("settlement_osm_id").reset_index(drop=True)

def prepare_grid(access_dir: Path, report: dict, threshold: float):
    summary = json.loads((access_dir/"accessibility_summary.json").read_text())
    if summary["input_retail_records"] != report["poi_count"]:
        raise ValueError("Accessibility data and current retail inventory do not match.")
    stamps = sorted({s["replication_timestamp"] for s in report["sources"] if s.get("replication_timestamp")})
    if summary["retail_snapshots"] != stamps:
        raise ValueError("Accessibility data and current retail snapshots do not match.")
    cols = ["grid_id","population","easting_m","northing_m","distance_grocery_km"]
    g = pd.read_csv(access_dir/"population_accessibility.csv", usecols=cols)
    if len(g) != summary["published_populated_grid_cells"] or g["grid_id"].duplicated().any():
        raise ValueError("Accessibility grid count or IDs disagree with summary.")
    if g[cols[1:]].isna().any().any() or (g["population"] <= 0).any():
        raise ValueError("Missing grid data or nonpositive population.")
    # Include small cells as well: several nearby hamlets may jointly support a site.
    demand = g.loc[g["distance_grocery_km"] >= threshold].reset_index(drop=True)
    if demand.empty: raise ValueError("No grid cells meet the selected access-gap threshold.")
    return g, demand

def build_candidates(anchors, pois, demand, radius_km, min_site_gap_km,
                     min_site_population, anchor_max_distance_km):
    anchors = anchors.copy()
    t = Transformer.from_crs("EPSG:4326","EPSG:3035",always_xy=True)
    anchors["easting_m"], anchors["northing_m"] = t.transform(
        anchors.longitude.to_numpy(),anchors.latitude.to_numpy())
    axy = anchors[["easting_m","northing_m"]].to_numpy()
    grocery = pois.loc[pois.category.isin({"supermarket","convenience_grocery"})].reset_index(drop=True)
    if grocery.empty: raise ValueError("No mapped grocery stores.")
    near, idx = cKDTree(grocery[["easting_m","northing_m"]].to_numpy()).query(axy,k=1,workers=-1)
    anchors["nearest_existing_grocery_km"] = near / 1000
    anchors["nearest_existing_grocery_osm_key"] = grocery.osm_key.to_numpy()[idx]
    anchors["nearest_existing_grocery_retailer"] = grocery.retailer.fillna("Unknown").to_numpy()[idx]
    dxy = demand[["easting_m","northing_m"]].to_numpy()
    dtree = cKDTree(dxy)
    dclose, _ = dtree.query(axy,k=1,workers=-1)
    anchors["nearest_underserved_cell_km"] = dclose/1000
    anchors = anchors.loc[
        (anchors.nearest_existing_grocery_km >= min_site_gap_km) &
        (anchors.nearest_underserved_cell_km <= anchor_max_distance_km)
    ].reset_index(drop=True)
    if anchors.empty: raise RuntimeError("No settlement anchors meet screening rules.")
    axy = anchors[["easting_m","northing_m"]].to_numpy()
    neighbors = dtree.query_ball_point(axy,radius_km*1000,workers=-1)
    pop = demand.population.to_numpy(dtype=np.int64)
    old_d = demand.distance_grocery_km.to_numpy()
    selected_rows, cells, gains = [], [], []
    for i, ids in enumerate(neighbors):
        ids = np.array(sorted(ids),dtype=np.int64)
        if not len(ids): continue
        n = int(pop[ids].sum())
        if n < min_site_population: continue
        new_d = np.linalg.norm(dxy[ids]-axy[i],axis=1)/1000
        gain = pop[ids]*np.maximum(0,old_d[ids]-new_d)
        row = anchors.iloc[i].to_dict()
        row.update(potential_covered_population=n,
                   potential_covered_cells=int(len(ids)),
                   potential_person_km_reduction=float(gain.sum()))
        selected_rows.append(row); cells.append(ids); gains.append(gain)
    if not selected_rows: raise RuntimeError("No anchor catchments meet minimum population.")
    return pd.DataFrame(selected_rows),cells,gains

def greedy_choose(candidates, cells, gains, demand_population, max_sites, min_marginal):
    """Lazy greedy maximum coverage: each census cell counted once."""
    pop = np.asarray(demand_population,dtype=np.int64)
    covered = np.zeros(len(pop),dtype=bool)
    heap = [(-int(row.potential_covered_population),-float(row.potential_person_km_reduction),i)
            for i,row in enumerate(candidates.itertuples(index=False))]
    heapq.heapify(heap)
    records = []
    cumulative = 0
    while heap and len(records) < max_sites:
        neg_bound,neg_gain,i = heapq.heappop(heap)
        ids = cells[i]
        fresh = ~covered[ids]
        marginal = int(pop[ids[fresh]].sum())
        if marginal < min_marginal:
            # Upper bounds never increase, so this anchor is no longer eligible.
            continue
        gain = float(gains[i][fresh].sum())
        if marginal < -neg_bound:
            heapq.heappush(heap,(-marginal,-gain,i))
            continue
        covered[ids[fresh]]=True
        cumulative += marginal
        row = candidates.iloc[i].to_dict()
        row.update(rank=len(records)+1,newly_covered_population=marginal,
                   newly_covered_cells=int(fresh.sum()),incremental_person_km_reduction=gain,
                   cumulative_covered_population=cumulative,
                   cumulative_percent_of_underserved_population=100*cumulative/pop.sum())
        records.append(row)
        if len(records)%100==0:
            print(f"Selected {len(records):,} anchors; provisional coverage {cumulative:,} residents",flush=True)
    if not records: raise RuntimeError("No sites meet minimum incremental coverage.")
    if cumulative != int(pop[covered].sum()):
        raise RuntimeError("Coverage consistency check failed.")
    return pd.DataFrame(records)

def save_map(demand, selected, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,11),dpi=160)
    ax.set_aspect("equal"); ax.set_facecolor("#f1f5f9")
    ax.scatter(demand.easting_m,demand.northing_m,s=1,c="#c9a58b",alpha=.55,
               linewidths=0,label="Underserved census cells")
    ax.scatter(selected.easting_m,selected.northing_m,s=8,c="#117b8b",alpha=.85,
               linewidths=0,label="Selected settlement anchors")
    top=selected.head(100)
    ax.scatter(top.easting_m,top.northing_m,s=20,c="#cf302c",alpha=.9,
               linewidths=0,label="First 100 anchors (or fewer)")
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.legend(loc="lower left",fontsize=9)
    fig.text(.09,.962,"DORFBAYES  /  PHASE 2B",size=11,weight="bold",color="#475569")
    fig.text(.09,.925,"Provisional grocery location anchors",size=19,weight="bold",color="#132a38")
    fig.text(.09,.895,f"{len(selected):,} named settlements • greedy maximum-coverage screening",size=10,color="#475569")
    fig.text(.09,.035,"Population: Statistische Ämter des Bundes und der Länder, Zensus 2022\n"
             "Locations: © OpenStreetMap contributors, ODbL 1.0 • Geofabrik\n"
             "Settlement centres, not verified parcels or road-access locations.",size=8,color="#475569")
    fig.subplots_adjust(left=.09,right=.91,top=.87,bottom=.105)
    fig.savefig(path,bbox_inches="tight",pad_inches=.22);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path("data/raw"))
    p.add_argument("--retail-dir",type=Path,default=Path("data/nationwide"))
    p.add_argument("--access-dir",type=Path,default=Path("data/accessibility"))
    p.add_argument("--out",type=Path,default=Path("data/locations"))
    p.add_argument("--gap-km",type=float,default=3.0)
    p.add_argument("--catchment-km",type=float,default=2.5)
    p.add_argument("--site-min-gap-km",type=float,default=1.5)
    p.add_argument("--anchor-max-distance-km",type=float,default=1.5)
    p.add_argument("--min-catchment-population",type=int,default=100)
    p.add_argument("--min-incremental-population",type=int,default=50)
    p.add_argument("--max-sites",type=int,default=1000)
    p.add_argument("--reuse-settlements",action="store_true")
    p.add_argument("--no-map",action="store_true")
    args=p.parse_args()
    if not all(np.isfinite(x) and x>0 for x in [args.gap_km,args.catchment_km,args.site_min_gap_km,args.anchor_max_distance_km]):
        p.error("Distances must be positive and finite.")
    if args.catchment_km >= args.gap_km:
        p.error("Catchment must be smaller than access-gap threshold so covered cells improve.")
    if min(args.min_catchment_population,args.min_incremental_population,args.max_sites)<1:
        p.error("Population limits and number of sites must be positive.")
    args.out.mkdir(parents=True,exist_ok=True)
    print("Loading nationwide retail and access data...",flush=True)
    pois,retail_report=load_pois(args.retail_dir)
    _,demand=prepare_grid(args.access_dir,retail_report,args.gap_km)
    identity=source_identity(retail_report)
    anchor_path=args.out/"settlement_anchors.csv"
    manifest_path=args.out/"settlement_manifest.json"
    if args.reuse_settlements:
        old=json.loads(manifest_path.read_text())
        if old["sources"]!=identity or set(old["place_types"])!=PLACE_TYPES:
            raise ValueError("Cached settlement extracts do not match Phase 1 sources.")
        anchors=pd.read_csv(anchor_path,low_memory=False)
        if len(anchors)!=old["settlement_count"] or anchors.settlement_osm_id.duplicated().any():
            raise ValueError("Settlement cache does not match its manifest.")
        print(f"Reusing {len(anchors):,} extracted settlement anchors.",flush=True)
    else:
        anchors=extract_settlements(args.raw,identity)
        anchors.to_csv(anchor_path,index=False)
        manifest_path.write_text(json.dumps({"sources":identity,"place_types":sorted(PLACE_TYPES),
            "settlement_count":len(anchors)},indent=2))
    print(f"Found {len(anchors):,} mapped named settlement nodes.",flush=True)
    print(f"Underserved population across all qualifying cells: {int(demand.population.sum()):,}",flush=True)
    print("Building candidate catchments...",flush=True)
    candidates,cells,gains=build_candidates(anchors,pois,demand,args.catchment_km,args.site_min_gap_km,
        args.min_catchment_population,args.anchor_max_distance_km)
    print(f"{len(candidates):,} named candidate anchors after screening.",flush=True)
    selected=greedy_choose(candidates,cells,gains,demand.population.to_numpy(),args.max_sites,args.min_incremental_population)
    candidates.sort_values("potential_covered_population",ascending=False).to_csv(
        args.out/"settlement_candidates.csv",index=False,float_format="%.6f")
    selected.to_csv(args.out/"ranked_locations.csv",index=False,float_format="%.6f")
    scenarios=[]
    for budget in (100,500,1000):
        chosen=selected.head(budget)
        scenarios.append({"site_budget":budget,"selected_anchors":len(chosen),
            "provisional_unique_residents_covered":int(chosen.newly_covered_population.sum()),
            "percent_of_eligible_grid_population":round(100*chosen.newly_covered_population.sum()/demand.population.sum(),4)})
    report={"phase":"2B","method":"Named OSM settlement nodes; greedy maximum coverage of underserved 1 km cell centres",
        "source":"© OpenStreetMap contributors, ODbL 1.0; Zensus 2022",
        "eligible_cells":len(demand),"published_population_in_eligible_cells":int(demand.population.sum()),
        "mapped_settlement_nodes":len(anchors),"screened_candidate_anchors":len(candidates),
        "selected_anchors":len(selected),"unique_provisional_population_covered":int(selected.newly_covered_population.sum()),
        "assumptions":{"gap_km":args.gap_km,"catchment_km":args.catchment_km,
            "site_min_gap_km":args.site_min_gap_km,"anchor_max_distance_km":args.anchor_max_distance_km,
            "min_catchment_population":args.min_catchment_population,"min_incremental_population":args.min_incremental_population},
        "scenarios":scenarios,
        "limitations":["Euclidean access, not travel time; foreign stores not yet included.",
            "Named village/hamlet/town nodes are candidate anchors, not verified storefronts.",
            "Potential catchment residents are not expected customers or forecast sales.",
            "Greedy approximation; not proof of a globally optimal solution.",
            "Unnamed settlements and non-node place features can be missed.",
            "Store format, site feasibility, road access and data uncertainty require further analysis."]}
    (args.out/"location_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if not args.no_map: save_map(demand,selected,args.out/"candidate_locations_map.png")
    print(json.dumps(report,indent=2),flush=True)
    print(f"Finished. Outputs: {args.out}",flush=True)

if __name__=="__main__": main()
