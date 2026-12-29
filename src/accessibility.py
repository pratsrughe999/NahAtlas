"""DorfBayes Phase 2A — nationwide 1 km grocery-accessibility baseline.

Inputs: the Phase 1 nationwide OSM CSV and official Zensus 2022 ZIP.
Distances are projected straight-line distances (not routes/travel time).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

CENSUS_MEMBER = "Zensus2022_Bevoelkerungszahl_1km-Gitter.csv"
STATES = {
    "baden-wuerttemberg", "bayern", "berlin", "brandenburg", "bremen",
    "hamburg", "hessen", "mecklenburg-vorpommern", "niedersachsen",
    "nordrhein-westfalen", "rheinland-pfalz", "saarland", "sachsen",
    "sachsen-anhalt", "schleswig-holstein", "thueringen"
}
THRESHOLDS_KM = [1, 2, 3, 5, 10]
STORE_GROUPS = {
    "supermarket": {"supermarket"},
    "grocery": {"supermarket", "convenience_grocery"},
    "specialist": {"specialist_food"},
    "vending": {"food_vending"},
}

def load_census(path: Path) -> pd.DataFrame:
    """Read only the 1 km grid (leave the 100 m data zipped)."""
    with ZipFile(path) as archive:
        with archive.open(CENSUS_MEMBER) as source:
            grid = pd.read_csv(source, sep=";", encoding="utf-8-sig")
    grid = grid.rename(columns={
        "GITTER_ID_1km": "grid_id", "x_mp_1km": "easting_m",
        "y_mp_1km": "northing_m", "Einwohner": "population"
    })
    need = ["grid_id", "easting_m", "northing_m", "population"]
    if not set(need).issubset(grid.columns):
        raise ValueError(f"Unexpected census columns: {list(grid.columns)}")
    grid = grid[need].copy()
    for name in need[1:]:
        grid[name] = pd.to_numeric(grid[name], errors="raise")
    if grid.isna().any().any() or grid["grid_id"].duplicated().any():
        raise ValueError("Unexpected missing census field or duplicate grid ID")
    if not grid["grid_id"].str.startswith("CRS3035RES1000m").all():
        raise ValueError("Expected EPSG:3035 1 km census grid IDs")
    if (grid["population"] < 0).any():
        raise ValueError("Unexpected negative population entries; inspect documentation")
    grid = grid.loc[grid["population"] > 0].reset_index(drop=True)
    if grid.empty: raise ValueError("No populated cells")
    return grid

def load_pois(directory: Path) -> tuple[pd.DataFrame, dict]:
    report = json.loads((directory / "quality_report.json").read_text(encoding="utf-8"))
    sources = {s["extract"] for s in report["sources"]}
    if report["coverage"] != "nationwide_extract" or not (
        "germany" in sources or STATES.issubset(sources)
    ):
        raise ValueError("A completed nationwide Phase 1 extraction is required.")
    pois = pd.read_csv(directory / "grocery_pois.csv", low_memory=False, dtype={"osm_key": str})
    needed = {"osm_key", "longitude", "latitude", "category", "restricted_access", "retailer"}
    if not needed.issubset(pois.columns):
        raise ValueError(f"Missing required POI columns: {needed-set(pois.columns)}")
    if len(pois) != int(report["poi_count"]) or pois["osm_key"].duplicated().any():
        raise ValueError("POI file disagrees with quality report or contains repeated OSM IDs.")
    restricted = pois["restricted_access"].astype(str).str.lower().isin({"true", "1", "yes"})
    pois = pois.loc[~restricted].copy()
    for c in ("latitude", "longitude"):
        pois[c] = pd.to_numeric(pois[c], errors="raise")
    valid = (pois["latitude"].between(47,56) & pois["longitude"].between(5,16))
    if not valid.all():
        raise ValueError("Unexpected POI coordinates outside the coarse Germany bounding box.")
    t = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    pois["easting_m"], pois["northing_m"] = t.transform(
        pois["longitude"].to_numpy(), pois["latitude"].to_numpy()
    )
    if not np.isfinite(pois[["easting_m","northing_m"]].to_numpy()).all():
        raise ValueError("Coordinate transformation produced non-finite values.")
    return pois, report

def nearest(grid_xy: np.ndarray, store_xy: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    if len(store_xy) == 0:
        raise ValueError("A required store group has no records.")
    return cKDTree(store_xy).query(grid_xy, k=1, workers=-1)

def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    return float(v[np.searchsorted(np.cumsum(w), q * w.sum(), side="left")])

def calculate_accessibility(grid: pd.DataFrame, pois: pd.DataFrame) -> tuple[pd.DataFrame,dict]:
    grid = grid.copy()
    xy = grid[["easting_m", "northing_m"]].to_numpy(dtype=float)
    populations = grid["population"].to_numpy()
    info = {}
    for group, cats in STORE_GROUPS.items():
        stores = pois.loc[pois["category"].isin(cats)].reset_index(drop=True)
        if stores.empty:
            if group in ("supermarket", "grocery"):
                raise ValueError(f"No {group} locations")
            grid[f"distance_{group}_km"] = np.nan
            info[group] = {"mapped_access_points": 0, "status": "unavailable"}
            continue
        distance, idx = nearest(xy, stores[["easting_m","northing_m"]].to_numpy())
        d = distance / 1000
        grid[f"distance_{group}_km"] = d
        # OSM keys identify nearest mapped objects, not validated businesses.
        grid[f"nearest_{group}_osm_key"] = stores["osm_key"].to_numpy()[idx]
        if group in ("supermarket","grocery"):
            grid[f"nearest_{group}_retailer"] = stores["retailer"].fillna("Unknown").to_numpy()[idx]
        info[group] = {
            "mapped_access_points": int(len(stores)),
            "population_weighted_mean_km": round(float(np.average(d, weights=populations)), 4),
            "population_weighted_median_km": round(weighted_quantile(d,populations,.5),4),
            "population_weighted_p90_km": round(weighted_quantile(d,populations,.9),4),
            "thresholds": [{
                "threshold_km": threshold,
                "cells_beyond": int((d > threshold).sum()),
                "population_beyond": int(populations[d > threshold].sum()),
                "population_percent_beyond": round(float(populations[d > threshold].sum()/populations.sum()*100), 4)
            } for threshold in THRESHOLDS_KM],
        }
    if (grid["distance_grocery_km"] > grid["distance_supermarket_km"] + 1e-8).any():
        raise RuntimeError("Distance consistency check failed: grocery includes supermarkets.")
    t = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    grid["longitude"], grid["latitude"] = t.transform(grid["easting_m"].to_numpy(),grid["northing_m"].to_numpy())
    return grid, info

def save_map(grid: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    colors = ["#217a67","#79bfa3","#f4d68a","#e48b50","#b73649"]
    labels = ["0–1 km","1–2 km","2–3 km","3–5 km",">5 km"]
    bins = np.digitize(grid["distance_grocery_km"].to_numpy(), [1,2,3,5], right=True)
    fig, ax = plt.subplots(figsize=(9,11),dpi=160)
    ax.set_facecolor("#edf2f4")
    ax.scatter(grid["easting_m"],grid["northing_m"],c=bins,s=1,alpha=.8,
               cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,5.5,1),5),
               linewidths=0,rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.09,.965,"DORFBAYES   /   PHASE 2A",fontsize=10,color="#4f5966",weight="bold")
    fig.text(.09,.929,"Grocery access in Germany",fontsize=23,weight="bold",color="#132a38")
    fig.text(.09,.895,"1 km census cells • distance to nearest mapped supermarket or grocery store",fontsize=9,color="#4f5966")
    handles=[Line2D([0],[0],marker="s",linestyle="",markersize=8,color=c,label=l) for c,l in zip(colors,labels)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.067),ncol=5,frameon=False)
    fig.text(.09,.047,"Straight-line distance from cell centres; not travel time or verified grocery deserts.",fontsize=8,color="#4f5966")
    fig.text(.09,.025,"Population: Statistische Ämter des Bundes und der Länder, Zensus 2022\nRetail: © OpenStreetMap contributors, ODbL 1.0 • Geofabrik extracts",fontsize=8,color="#4f5966")
    fig.subplots_adjust(left=.09,right=.91,top=.87,bottom=.13)
    fig.savefig(path,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retail-dir", type=Path, default=Path("data/nationwide"))
    parser.add_argument("--census", type=Path, default=Path("data/census/population.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/accessibility"))
    parser.add_argument("--screen-min-population", type=int, default=100)
    parser.add_argument("--screen-min-distance-km", type=float, default=3.0)
    parser.add_argument("--no-map",action="store_true")
    args=parser.parse_args()
    if args.screen_min_population < 1 or not np.isfinite(args.screen_min_distance_km) or args.screen_min_distance_km <= 0:
        parser.error("Screening population and distance must be positive.")
    print("Loading census grid...",flush=True)
    grid=load_census(args.census)
    print(f"Loaded {len(grid):,} populated cells; published population sum: {grid.population.sum():,}",flush=True)
    print("Loading nationwide mapped retail locations...",flush=True)
    pois, report=load_pois(args.retail_dir)
    print(f"Loaded {len(pois):,} retail records after excluding explicitly restricted access points.",flush=True)
    print("Calculating projected nearest-neighbour distances...",flush=True)
    grid, info=calculate_accessibility(grid,pois)
    # A transparent, adjustable rule for screening only; not a profitability ranking.
    candidates=grid.loc[
        (grid["population"] >= args.screen_min_population) &
        (grid["distance_grocery_km"] >= args.screen_min_distance_km)
    ].copy()
    candidates["screening_proxy_person_km"]=candidates["population"]*candidates["distance_grocery_km"]
    candidates=candidates.sort_values(["screening_proxy_person_km","grid_id"],ascending=[False,True])
    args.out.mkdir(parents=True,exist_ok=True)
    grid.to_csv(args.out/"population_accessibility.csv",index=False,float_format="%.6f")
    candidates.to_csv(args.out/"screening_cells.csv",index=False,float_format="%.6f")
    summary={
        "phase":"2A",
        "coverage":"Germany census grid and nationwide German OSM extracts",
        "method":"Projected Euclidean distance from 1 km cell centre to nearest mapped POI; EPSG:3035",
        "census_date":"2022-05-15",
        "census_source":"Statistische Ämter des Bundes und der Länder, Zensus 2022",
        "retail_source":"© OpenStreetMap contributors, ODbL 1.0; Geofabrik",
        "retail_snapshots":sorted({s["replication_timestamp"] for s in report["sources"] if s.get("replication_timestamp")}),
        "published_populated_grid_cells":int(len(grid)),
        "published_population_sum":int(grid["population"].sum()),
        "input_retail_records":int(report["poi_count"]),
        "retail_records_after_access_filter":int(len(pois)),
        "store_groups":info,
        "screening_rule":{"min_population":args.screen_min_population,"min_grocery_distance_km":args.screen_min_distance_km,
                          "candidate_cells":int(len(candidates)),
                          "published_population_in_candidate_cells":int(candidates.population.sum()),
                          "ranking_proxy":"population × nearest grocery distance; illustrative, not calibrated"},
        "limitations":[
            "No road routing, opening-hours verification or demand labels.",
            "Cross-border retailers outside Germany not yet included; near-border access gaps can be overstated.",
            "Crowdsourced POIs may be incomplete, duplicated, closed, or misclassified.",
            "Census reference date and retail snapshot differ; published population is not a current headcount.",
            "Cell centres approximate residence locations. Screening cells are not verified installation sites.",
            "Specialist outlets, general stores/kiosks and vending machines are not assumed to offer complete grocery baskets."
        ]
    }
    (args.out/"accessibility_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    if not args.no_map: save_map(grid,args.out/"grocery_accessibility_map.png")
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    print(f"Finished. Outputs: {args.out}",flush=True)

if __name__=="__main__":
    main()
