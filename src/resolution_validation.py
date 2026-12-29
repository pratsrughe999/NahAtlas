"""DorfBayes Phase 3B: 1 km vs 100 m spatial-resolution sensitivity.

Run from project root: python -m src.resolution_validation
Streams the 100 m census CSV inside the existing ZIP. No new dataset required.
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

if __package__:
    from .accessibility import load_pois
    from .locations import prepare_grid
else:
    from accessibility import load_pois
    from locations import prepare_grid

FINE_MEMBER="Zensus2022_Bevoelkerungszahl_100m-Gitter.csv"
KEY="settlement_osm_id"

def load_portfolios(locations_dir, robustness_dir):
    b=pd.read_csv(locations_dir/"ranked_locations.csv",low_memory=False)
    r=pd.read_csv(robustness_dir/"robust_ranked_locations.csv",low_memory=False)
    for frame,order in ((b,"rank"),(r,"robust_rank")):
        if frame.empty or frame[KEY].duplicated().any():
            raise ValueError("Saved ranking is empty or contains duplicate settlement IDs.")
        if sorted(frame[order].tolist())!=list(range(1,len(frame)+1)):
            raise ValueError("Ranking positions are not consecutive.")
    b=b.sort_values("rank");r=r.sort_values("robust_rank")
    cols=[KEY,"settlement_name","place_type","latitude","longitude","source_extracts","osm_url"]
    combined=pd.concat([b[cols],r[cols]],ignore_index=True)
    if (combined.groupby(KEY)[["latitude","longitude"]].max()-
        combined.groupby(KEY)[["latitude","longitude"]].min()).abs().max().max()>1e-5:
        raise ValueError("Conflicting settlement coordinates across saved portfolios.")
    combined=combined.drop_duplicates(KEY).reset_index(drop=True)
    combined=combined.merge(b[[KEY,"rank"]].rename(columns={"rank":"baseline_rank"}),
                            on=KEY,how="left",validate="one_to_one")
    combined=combined.merge(r[[KEY,"robust_rank","scenario_selected_count","scenario_selection_frequency"]],
                            on=KEY,how="left",validate="one_to_one")
    t=Transformer.from_crs("EPSG:4326","EPSG:3035",always_xy=True)
    combined["easting_m"],combined["northing_m"]=t.transform(combined.longitude.to_numpy(),combined.latitude.to_numpy())
    return combined,b[KEY].astype(int).tolist(),r[KEY].astype(int).tolist()

def stream_fine(path,site_xy,grocery_tree,catchment_km,gap_km,chunk_size=200000):
    """Retain only eligible 100 m cells within range of an active portfolio site."""
    if not len(site_xy): raise ValueError("No active candidate locations.")
    site_tree=cKDTree(site_xy)
    total_count,total_pop,local_count,local_pop=0,0,0,0
    retained=[]
    rename={"GITTER_ID_100m":"grid_id","x_mp_100m":"easting_m",
            "y_mp_100m":"northing_m","Einwohner":"population"}
    with ZipFile(path) as archive:
        with archive.open(FINE_MEMBER) as file:
            reader=pd.read_csv(file,sep=";",encoding="utf-8-sig",chunksize=chunk_size)
            for chunk in reader:
                if not set(rename).issubset(chunk.columns):
                    raise ValueError(f"Unexpected 100 m census columns: {list(chunk.columns)}")
                c=chunk.rename(columns=rename)[list(rename.values())]
                if c.isna().any().any() or not c.grid_id.str.startswith("CRS3035RES100m").all():
                    raise ValueError("Missing fields or unexpected 100 m grid reference.")
                for field in ("easting_m","northing_m","population"):
                    c[field]=pd.to_numeric(c[field],errors="raise")
                if (c.population<0).any(): raise ValueError("Unexpected negative population.")
                c=c.loc[c.population>0]
                total_count+=len(c);total_pop+=int(c.population.sum())
                xy=c[["easting_m","northing_m"]].to_numpy(dtype=float)
                if not len(xy): continue
                distance_to_site,_=site_tree.query(xy,k=1,workers=-1)
                near=distance_to_site<=catchment_km*1000
                if near.any():
                    local=c.loc[near].copy()
                    local_count+=len(local);local_pop+=int(local.population.sum())
                    distance,_=grocery_tree.query(xy[near],k=1,workers=-1)
                    local["distance_grocery_km"]=distance/1000
                    keep=local.loc[local.distance_grocery_km>=gap_km]
                    if not keep.empty: retained.append(keep)
                if total_count//1000000 != (total_count-len(c))//1000000:
                    print(f"100 m cells read: {total_count:,}...",flush=True)
    if not retained: raise ValueError("No eligible 100 m cells near active candidate locations.")
    out=pd.concat(retained,ignore_index=True)
    if out.grid_id.duplicated().any(): raise ValueError("Duplicate 100 m grid IDs in retained cells.")
    stats={"national_published_positive_cells":int(total_count),
           "national_published_population_sum":int(total_pop),
           "positive_cells_near_portfolios":int(local_count),
           "population_near_portfolios_before_gap_filter":int(local_pop),
           "eligible_cells_near_portfolios":len(out),
           "eligible_population_near_portfolios":int(out.population.sum())}
    return out,stats

def coarse_subset(full_grid,site_xy,catchment_km,gap_km):
    xy=full_grid[["easting_m","northing_m"]].to_numpy(dtype=float)
    d,_=cKDTree(site_xy).query(xy,k=1,workers=-1)
    near=d<=catchment_km*1000
    subset=full_grid.loc[near & (full_grid.distance_grocery_km>=gap_km)].reset_index(drop=True)
    if subset.empty: raise ValueError("No eligible 1 km cells near active sites.")
    return subset, {"national_published_positive_cells":len(full_grid),
                    "national_published_population_sum":int(full_grid.population.sum()),
                    "positive_cells_near_portfolios":int(near.sum()),
                    "population_near_portfolios_before_gap_filter":int(full_grid.loc[near,"population"].sum()),
                    "eligible_cells_near_portfolios":len(subset),
                    "eligible_population_near_portfolios":int(subset.population.sum())}

def catchments(sites,grid,radius_km):
    tree=cKDTree(grid[["easting_m","northing_m"]].to_numpy(dtype=float))
    active=sites.loc[sites.active]
    neighbors=tree.query_ball_point(active[["easting_m","northing_m"]].to_numpy(),radius_km*1000,workers=-1)
    lookup={int(oid):np.asarray(ix,dtype=np.int64) for oid,ix in zip(active[KEY],neighbors)}
    empty=np.empty(0,dtype=np.int64)
    return {int(oid):lookup.get(int(oid),empty) for oid in sites[KEY]}

def incremental(ids,lookup,pop):
    covered=np.zeros(len(pop),dtype=bool)
    result=[];total=0
    for r,oid in enumerate(ids,1):
        ix=lookup[int(oid)]
        fresh=ix[~covered[ix]]
        n=int(pop[fresh].sum())
        covered[fresh]=True
        total+=n
        result.append({"rank":r,KEY:oid,"incremental_population":n,"cumulative_population":total})
    assert total==int(pop[covered].sum())
    return pd.DataFrame(result)

def plot_comparison(site_results,portfolio_results,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.2),dpi=160)
    valid=site_results.loc[site_results.active]
    a=valid.potential_population_1km.to_numpy()
    b=valid.potential_population_100m.to_numpy()
    ax.scatter(a,b,s=8,c="#157b8b",alpha=.45,linewidths=0)
    limit=max(1,a.max(),b.max())
    ax.plot([0,limit],[0,limit],color="#64748b",linestyle="--",linewidth=1)
    ax.set_xlabel("1 km grid catchment population")
    ax.set_ylabel("100 m grid catchment population")
    ax.set_title("Candidate-level spatial resolution",loc="left",weight="bold")
    n=int(portfolio_results.site_budget.max())
    v=portfolio_results.loc[portfolio_results.site_budget==n]
    x=np.arange(len(v))
    bx.bar(x-.18,v.population_1km/1e6,.36,label="1 km grid",color="#a2b3c8")
    bx.bar(x+.18,v.population_100m/1e6,.36,label="100 m grid",color="#157b8b")
    bx.set_xticks(x,v.portfolio)
    bx.set_ylabel("Unique eligible residents (millions)")
    bx.set_title(f"Portfolio comparison | {n:,} site budget",loc="left",weight="bold")
    bx.legend(frameon=False)
    for axis in (ax,bx):
        axis.grid(alpha=.17);axis.set_axisbelow(True)
        for s in ("top","right"):axis.spines[s].set_visible(False)
    fig.text(.1,.025,"Same Euclidean gap/catchment rules at both resolutions; not independent observations or sales estimates.\n"
        "Population: Statistische Ämter des Bundes und der Länder, Zensus 2022. Locations: © OpenStreetMap contributors, ODbL 1.0.",
        fontsize=8,color="#475569")
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(path,bbox_inches="tight");plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retail-dir",type=Path,default=Path("data/nationwide"))
    p.add_argument("--access-dir",type=Path,default=Path("data/accessibility"))
    p.add_argument("--locations-dir",type=Path,default=Path("data/locations"))
    p.add_argument("--robustness-dir",type=Path,default=Path("data/robustness"))
    p.add_argument("--census",type=Path,default=Path("data/census/population.zip"))
    p.add_argument("--out",type=Path,default=Path("data/resolution_validation"))
    p.add_argument("--gap-km",type=float,default=3.0)
    p.add_argument("--catchment-km",type=float,default=2.5)
    p.add_argument("--site-min-gap-km",type=float,default=1.5)
    p.add_argument("--chunk-size",type=int,default=200000)
    p.add_argument("--no-chart",action="store_true")
    args=p.parse_args()
    if not all(np.isfinite(x) and x>0 for x in [args.gap_km,args.catchment_km,args.site_min_gap_km]):
        p.error("Distances must be positive and finite.")
    if args.catchment_km>=args.gap_km: p.error("Catchment must be smaller than access gap.")
    if args.chunk_size<1000: p.error("Chunk size must be at least 1000.")
    print("Loading existing portfolios and mapped grocery stores...",flush=True)
    sites,bids,rids=load_portfolios(args.locations_dir,args.robustness_dir)
    pois,report=load_pois(args.retail_dir)
    full_grid,_=prepare_grid(args.access_dir,report,args.gap_km)
    stores=pois.loc[pois.category.isin({"supermarket","convenience_grocery"})]
    if stores.empty: raise ValueError("No mapped grocery stores.")
    grocery_tree=cKDTree(stores[["easting_m","northing_m"]].to_numpy(dtype=float))
    dist,_=grocery_tree.query(sites[["easting_m","northing_m"]].to_numpy(),workers=-1)
    sites["nearest_existing_grocery_km"]=dist/1000
    sites["active"]=sites.nearest_existing_grocery_km>=args.site_min_gap_km
    if not sites.active.any(): raise ValueError("No site meets common competition criterion.")
    active_xy=sites.loc[sites.active,["easting_m","northing_m"]].to_numpy()
    print(f"{len(sites):,} distinct portfolio locations; {int(sites.active.sum()):,} meet common site-gap criterion.",flush=True)
    print("Evaluating 1 km grid...",flush=True)
    coarse,coarse_stats=coarse_subset(full_grid,active_xy,args.catchment_km,args.gap_km)
    print("Streaming 100 m census grid from existing ZIP...",flush=True)
    fine,fine_stats=stream_fine(args.census,active_xy,grocery_tree,args.catchment_km,args.gap_km,args.chunk_size)
    print(f"100 m positive cells read: {fine_stats['national_published_positive_cells']:,}",flush=True)
    print(f"Eligible fine-resolution cells near portfolio sites: {len(fine):,}",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    c_lookup=catchments(sites,coarse,args.catchment_km)
    f_lookup=catchments(sites,fine,args.catchment_km)
    cpop=coarse.population.to_numpy(dtype=np.int64)
    fpop=fine.population.to_numpy(dtype=np.int64)
    sites["potential_population_1km"]=[int(cpop[c_lookup[int(oid)]].sum()) for oid in sites[KEY]]
    sites["potential_population_100m"]=[int(fpop[f_lookup[int(oid)]].sum()) for oid in sites[KEY]]
    sites["population_difference_100m_minus_1km"]=sites.potential_population_100m-sites.potential_population_1km
    sites["population_change_percent"]=np.where(sites.potential_population_1km>0,
        100*sites.population_difference_100m_minus_1km/sites.potential_population_1km,np.nan)
    sites.to_csv(args.out/"location_resolution_comparison.csv",index=False,float_format="%.6f")
    rows=[]
    for name,ids in [("baseline",bids),("robust",rids)]:
        c=incremental(ids,c_lookup,cpop)
        f=incremental(ids,f_lookup,fpop)
        joined=c.merge(f,on=["rank",KEY],suffixes=("_1km","_100m"),validate="one_to_one")
        joined=joined.merge(sites[[KEY,"active","settlement_name","latitude","longitude"]],on=KEY,validate="one_to_one")
        joined.to_csv(args.out/f"{name}_incremental_coverage.csv",index=False,float_format="%.6f")
        for n in sorted(set([min(100,len(ids)),min(500,len(ids)),len(ids)])):
            cr=int(c.iloc[n-1].cumulative_population);fr=int(f.iloc[n-1].cumulative_population)
            rows.append({"portfolio":name,"site_budget":n,"active_sites":int(joined.head(n).active.sum()),
                "population_1km":cr,"population_100m":fr,"difference_100m_minus_1km":fr-cr,
                "change_percent":100*(fr-cr)/cr if cr else None})
    comparison=pd.DataFrame(rows)
    comparison.to_csv(args.out/"resolution_portfolio_comparison.csv",index=False,float_format="%.6f")
    valid=sites.loc[sites.active]
    if len(valid)>1 and valid.potential_population_1km.nunique()>1 and valid.potential_population_100m.nunique()>1:
        correlation=float(valid[["potential_population_1km","potential_population_100m"]].corr(method="spearman").iloc[0,1])
    else: correlation=None
    summary={"phase":"3B","method":"Same fixed Euclidean criteria, evaluate existing portfolios at 1 km and 100 m census resolutions; no reranking",
        "common_criteria":{"gap_km":args.gap_km,"catchment_km":args.catchment_km,"site_min_gap_km":args.site_min_gap_km},
        "combined_distinct_sites":len(sites),"active_sites":int(sites.active.sum()),
        "coarse_grid":coarse_stats,"fine_grid":fine_stats,
        "candidate_rank_correlation_spearman":correlation,
        "portfolio_comparison":rows,
        "limitations":["Resolution comparison uses the same underlying 2022 census, not independent data.",
            "Publication perturbation/suppression and spatial allocation can cause counts to differ between grid resolutions.",
            "Fixed site and access gap criteria applied equally to both portfolios; some selected sites may be ineligible.",
            "Euclidean distances are not road distances; candidate nodes are settlement centres, not approved parcels.",
            "Population coverage is not commercial demand or forecast customer counts.",
            "Cross-border stores and missing/closed stores not yet corrected."]}
    (args.out/"resolution_validation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if not args.no_chart: plot_comparison(sites,comparison,args.out/"resolution_comparison.png")
    print(json.dumps(summary,indent=2),flush=True)
    print(f"Finished. Outputs: {args.out}",flush=True)

if __name__=="__main__":
    main()
