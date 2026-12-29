"""DorfBayes Phase 5B: exploratory vending vs micro-store format screening.

Run: python -m src.format_screening
No new downloads or model fitting. Uses 100 m Euclidean portfolio estimates
and the completed road pilot; never extrapolates road access to untested sites.
All population thresholds are transparent hypothetical screening assumptions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

if __package__:
    from .accessibility import load_pois
else:
    from accessibility import load_pois

KEY = "settlement_osm_id"
SCENARIOS = {
    "inclusive": (200, 1000),
    "reference": (300, 1500),
    "restrictive": (500, 2000),
}
LABELS = ["below_population_screen", "vending_study", "micro_store_study"]
NO_CLASS = "requires_access_review"


def classify(pop, vending_min, shop_min):
    """Population-only screening label; not an estimate of profitability."""
    pop = np.asarray(pop, dtype=float)
    return np.select(
        [~np.isfinite(pop), pop >= shop_min, pop >= vending_min],
        [NO_CLASS, LABELS[2], LABELS[1]], default=LABELS[0],
    )


def truth(series):
    values = series.astype(str).str.lower()
    if not values.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Unexpected active-site flags.")
    return values.isin(["true", "1"])


def read_inputs(resolution_dir, road_dir):
    r = pd.read_csv(resolution_dir / "location_resolution_comparison.csv", low_memory=False)
    road = pd.read_csv(road_dir / "road_validated_locations.csv", low_memory=False)
    rs = json.loads((resolution_dir / "resolution_validation_summary.json").read_text())
    ds = json.loads((road_dir / "road_validation_summary.json").read_text())
    common = rs["common_criteria"]
    for field in ("gap_km", "catchment_km"):
        if not np.isclose(float(common[field]), float(ds[field])):
            raise ValueError(f"Resolution and road pilot differ in {field}; rerun with common criteria.")
    if r[KEY].duplicated().any() or road[KEY].duplicated().any():
        raise ValueError("Duplicate settlement IDs in input.")
    if len(road) != ds["sites_evaluated"]:
        raise ValueError("Road CSV and summary disagree on number of locations.")
    if not set(road[KEY]).issubset(set(r[KEY])):
        raise ValueError("Road pilot contains locations not in the resolution portfolio.")
    joined = road.merge(r[[KEY,"latitude","longitude","active","robust_rank",
                           "potential_population_100m"]],on=KEY,suffixes=("_road","_resolution"),
                        validate="one_to_one")
    for field in ("latitude","longitude","robust_rank"):
        if not np.allclose(joined[field+"_road"],joined[field+"_resolution"],atol=1e-5,rtol=0):
            raise ValueError(f"Road and resolution portfolio mismatch ({field}).")
    # The same fine census and Euclidean thresholds should agree, allowing
    # small coordinate-rounding boundary discrepancies to be flagged, not hidden.
    active = truth(joined.active)
    diff = joined.fine_euclidean_eligible_population - joined.potential_population_100m
    audit = {
        "road_sites_with_matching_euclidean_population": int((active & (diff == 0)).sum()),
        "road_active_sites_with_different_euclidean_population": int((active & (diff != 0)).sum()),
        "max_absolute_euclidean_population_difference_active_road_sites":
            int(diff[active].abs().max()) if active.any() else None,
    }
    road_cols = [KEY,"network_status","network_eligible_population",
                 "unknown_local_population","local_fine_population",
                 "nearest_grocery_road_km","anchor_gap_status","anchor_snap_m",
                 "fine_euclidean_eligible_population"]
    combined = r.merge(road[road_cols], on=KEY,how="left",validate="one_to_one")
    combined["active"] = truth(combined.active)
    baseline = combined.robust_rank.notna()
    if not baseline.any():
        raise ValueError("No robust-ranked sites found.")
    if sorted(combined.loc[baseline,"robust_rank"].tolist()) != list(range(1,int(baseline.sum())+1)):
        raise ValueError("Robust portfolio rank sequence is incomplete.")
    return combined, common, ds, audit


def nearest_context(frame, pois):
    """Mapped competitors for investigation, not a verified competitive index."""
    xy = frame[["easting_m","northing_m"]].to_numpy(float)
    groups = {
        "grocery": {"supermarket","convenience_grocery"},
        "supermarket": {"supermarket"},
        "food_vending": {"food_vending"},
        "specialist_food": {"specialist_food"},
    }
    for group, categories in groups.items():
        stores = pois.loc[pois.category.isin(categories)].reset_index(drop=True)
        if stores.empty:
            frame[f"nearest_mapped_{group}_km"] = np.nan
            frame[f"mapped_{group}_within_1km"] = np.nan
            frame[f"nearest_mapped_{group}_retailer"] = ""
            continue
        tree = cKDTree(stores[["easting_m","northing_m"]].to_numpy(float))
        distance, idx = tree.query(xy, workers=-1)
        frame[f"nearest_mapped_{group}_km"] = distance/1000
        # Counts are contextual only: existence/assortment and access unverified.
        frame[f"mapped_{group}_within_1km"] = tree.query_ball_point(
            xy, 1000, return_length=True, workers=-1)
        frame[f"nearest_mapped_{group}_retailer"] = stores.retailer.fillna("Unknown").to_numpy()[idx]
    return frame


def screen(frame, scenarios=SCENARIOS):
    out=frame.copy()
    active=out.active.astype(bool).to_numpy()
    road_present=out.network_status.notna().to_numpy()
    road_valid=(out.network_status.eq("evaluated") &
                pd.to_numeric(out.network_eligible_population,errors="coerce").notna()).to_numpy()
    euclidean=pd.to_numeric(out.potential_population_100m,errors="raise").to_numpy(float)
    road_pop=pd.to_numeric(out.network_eligible_population,errors="coerce").to_numpy(float)
    unknown=pd.to_numeric(out.unknown_local_population,errors="coerce").to_numpy(float)
    local=pd.to_numeric(out.local_fine_population,errors="coerce").to_numpy(float)
    if not np.isfinite(euclidean).all() or (euclidean<0).any():
        raise ValueError("Invalid fine population estimates.")
    if (road_valid & (~np.isfinite(unknown)|~np.isfinite(local)|(road_pop<0)|
        (unknown<0)|(road_pop+unknown>local))).any():
        raise ValueError("Invalid road-pilot counts.")
    out["evidence_level"]=np.select(
        [~active, road_valid, road_present],
        ["fails_common_site_gap", "road_pilot_screened", "road_pilot_unresolved"],
        default="euclidean_only")
    # Never replace an unsuccessful route measurement with a straight-line
    # population and present it as road-validated.
    primary=np.where(road_valid,road_pop,np.where(road_present,np.nan,euclidean))
    primary=np.where(active,primary,np.nan)
    stress=np.where(active & road_valid,road_pop+unknown,np.nan)
    out["screening_population"]=primary
    out["road_unresolved_fraction_of_local_population"]=np.divide(
        unknown,local,out=np.full(len(out),np.nan),where=np.isfinite(local)&(local>0))
    out["road_plus_unresolved_stress_population"]=stress
    out["road_minus_euclidean_population"]=np.where(road_valid,road_pop-euclidean,np.nan)
    scenario_cols=[]
    for label,(v,s) in scenarios.items():
        if not 0<=v<s:
            raise ValueError("Each threshold scenario must satisfy 0 <= vending < shop.")
        col=f"format_{label}"
        out[col]=classify(primary,v,s)
        scenario_cols.append(col)
    v,s=scenarios["reference"]
    out["format_if_all_unresolved_counted_stress"]=classify(stress,v,s)
    out["threshold_stable"]=out[scenario_cols].nunique(axis=1).eq(1)&np.isfinite(primary)
    out["road_unresolved_could_change_format_screen"] = (
        np.isfinite(stress)&(out.format_reference!=out.format_if_all_unresolved_counted_stress)
    )
    out["nearby_mapped_food_vending_flag"] = out["mapped_food_vending_within_1km"].fillna(0).gt(0)
    out["field_assessment_priority"] = np.select([
        ~np.isfinite(primary),
        road_valid & out.threshold_stable.to_numpy() &
            (out.format_reference.to_numpy()!=LABELS[0]) &
            ~out.road_unresolved_could_change_format_screen.to_numpy(),
        road_valid,
    ], ["access_review_first","road_screened_stable_thresholds","road_screened_check_sensitivity"],
       default="road_validation_required")
    return out


def counts(frame):
    return {str(k):int(v) for k,v in frame.value_counts(dropna=False).items()}


def make_summary(results, criteria, road_summary, audit):
    robust=results.loc[results.robust_rank.notna()]
    pilot=robust.loc[robust.network_status.notna()]
    euclidean=robust.loc[robust.evidence_level.eq("euclidean_only")]
    groups={
        "all_distinct_portfolio_sites":results,
        "robust_portfolio":robust,
        "robust_road_pilot_sites":pilot,
        "robust_euclidean_only_active_sites":euclidean,
    }
    group_results={}
    for label,g in groups.items():
        group_results[label]={
            "locations":len(g),
            "evidence_levels":counts(g.evidence_level),
            "reference_format_screen":counts(g.format_reference),
            "threshold_stable_sites":int(g.threshold_stable.sum()),
            "road_unresolved_could_change_format_sites":int(g.road_unresolved_could_change_format_screen.sum()),
            "by_threshold_scenario":{name:counts(g[f"format_{name}"]) for name in SCENARIOS},
        }
    return {
        "phase":"5B",
        "method":"Scenario-based format screening using common 100 m resident catchments and road pilot results where available",
        "common_access_criteria":criteria,
        "threshold_scenarios":{k:{"vending_min_residents":v,"micro_store_min_residents":s}
                               for k,(v,s) in SCENARIOS.items()},
        "input_alignment_audit":audit,
        "portfolio_results":group_results,
        "road_pilot_unique_network_screened_population":road_summary["unique_network_screened_eligible_population"],
        "road_pilot_unique_unresolved_population":road_summary["unique_unknown_local_population_not_already_counted"],
        "limitations":[
            "Population thresholds are illustrative hypotheses, not empirically validated format economics.",
            "Both formats use the same catchment radius for this comparison, not format-specific travel behavior.",
            "Euclidean-only sites remain unvalidated by road routing.",
            "Stress case counts all unresolved local residents as eligible only to test label sensitivity; not a probability or a rigorous upper bound.",
            "Mapped nearby vending and specialist outlets are context, not confirmed substitutes for groceries.",
            "Candidate catchments overlap. Do not sum per-site populations as unique national residents.",
            "2022 population and mapped outlets do not establish footfall, capture rate, sales, costs, permits or installation feasibility.",
        ],
    }


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    robust=results.loc[results.robust_rank.notna()]
    subsets=[robust.loc[robust.network_status.notna()],
             robust.loc[robust.evidence_level.eq("euclidean_only")]]
    labels=["Below screen","Vending study","Micro-store study","Access review"]
    keys=LABELS+[NO_CLASS]
    colors=["#9099a6","#30a49b","#345c9c","#d89c40"]
    fig,axes=plt.subplots(1,2,figsize=(12,5),dpi=160)
    for ax,g,title in zip(axes,subsets,["Road pilot","Euclidean-only sites"]):
        base=np.zeros(len(SCENARIOS))
        for key,label,color in zip(keys,labels,colors):
            values=np.array([int(g[f"format_{s}"].eq(key).sum()) for s in SCENARIOS])
            ax.bar(list(SCENARIOS),values,bottom=base,color=color,label=label)
            for i,value in enumerate(values):
                if value>0:
                    ax.text(i,base[i]+value/2,str(value),ha="center",va="center",fontsize=8,
                            color="white" if key in (LABELS[1],LABELS[2]) else "#18222f")
            base+=values
        ax.set_title(title+f" (n={len(g)})")
        ax.set_ylabel("Candidate locations")
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",ncol=4,frameon=False)
    fig.suptitle("DorfBayes | Illustrative retail format threshold sensitivity",fontweight="bold")
    fig.tight_layout(rect=[0,.10,1,.94])
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)


def self_test():
    assert classify([0,299,300,1499,1500,np.nan],300,1500).tolist()==[
        LABELS[0],LABELS[0],LABELS[1],LABELS[1],LABELS[2],NO_CLASS]
    fixture=pd.DataFrame({
        "active":[True,True,True,False,True,True],
        "network_status":["evaluated","evaluated",np.nan,np.nan,"anchor_unsnapped","evaluated"],
        "potential_population_100m":[1400,2200,2000,3000,2500,1000],
        "network_eligible_population":[1200,2100,np.nan,np.nan,np.nan,250],
        "unknown_local_population":[400,20,np.nan,np.nan,1000,50],
        "local_fine_population":[1800,2300,np.nan,np.nan,1000,700],
        "mapped_food_vending_within_1km":[0,1,0,0,0,0],
    })
    output=screen(fixture)
    assert output.format_reference.tolist()==[LABELS[1],LABELS[2],LABELS[2],NO_CLASS,NO_CLASS,LABELS[0]]
    assert output.road_unresolved_could_change_format_screen.tolist()==[True,False,False,False,False,True]
    assert output.evidence_level.tolist()==["road_pilot_screened","road_pilot_screened","euclidean_only",
        "fails_common_site_gap","road_pilot_unresolved","road_pilot_screened"]
    assert output.threshold_stable.iloc[1] and not output.threshold_stable.iloc[0]
    print("Format thresholds, unresolved-route stress case and evidence separation tests passed.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolution-dir",type=Path,default=Path("data/resolution_validation"))
    p.add_argument("--road-dir",type=Path,default=Path("data/road_validation"))
    p.add_argument("--retail-dir",type=Path,default=Path("data/nationwide"))
    p.add_argument("--out",type=Path,default=Path("data/format_screening"))
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    print("Loading 100 m estimates and road-pilot results...",flush=True)
    sites,criteria,road_summary,audit=read_inputs(args.resolution_dir,args.road_dir)
    pois,_=load_pois(args.retail_dir)
    print(f"Adding nearby mapped retail context to {len(sites):,} distinct portfolio locations...",flush=True)
    sites=nearest_context(sites,pois)
    results=screen(sites).sort_values(["robust_rank","baseline_rank"],na_position="last")
    summary=make_summary(results,criteria,road_summary,audit)
    args.out.mkdir(parents=True,exist_ok=True)
    results.to_csv(args.out/"all_portfolio_format_screening.csv",index=False,float_format="%.6f")
    robust=results.loc[results.robust_rank.notna()]
    robust.to_csv(args.out/"robust_portfolio_format_screening.csv",index=False,float_format="%.6f")
    robust.loc[robust.network_status.notna()].to_csv(
        args.out/"road_pilot_format_screening.csv",index=False,float_format="%.6f")
    (args.out/"format_screening_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    plot(results,args.out/"format_threshold_sensitivity.png")
    print(json.dumps(summary,indent=2))
    print(f"Finished. Outputs: {args.out}")


if __name__=="__main__":
    main()
