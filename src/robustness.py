"""DorfBayes Phase 3A — scenario robustness and portfolio optimization.

Run: python -m src.robustness
Equal-weight scenarios are sensitivity assumptions, not Bayesian probabilities.
No new raw map downloads are needed.
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

if __package__:
    from .accessibility import load_pois
    from .locations import PLACE_TYPES, source_identity, prepare_grid, build_candidates, greedy_choose
else:
    from accessibility import load_pois
    from locations import PLACE_TYPES, source_identity, prepare_grid, build_candidates, greedy_choose

# All catchments are shorter than their scenario's existing-grocery threshold.
# Name, access gap, new catchment, min site distance from grocery, max anchor
# distance from eligible cell, minimum catchment and marginal populations.
SCENARIOS = [
    ("baseline", 3.0, 2.5, 1.5, 1.5, 100, 50),
    ("short_catchment", 3.0, 1.5, 1.5, 1.5, 100, 50),
    ("medium_catchment", 3.0, 2.0, 1.5, 1.5, 100, 50),
    ("broader_eligibility", 2.5, 2.0, 1.25, 1.5, 100, 50),
    ("strict_access_gap", 4.0, 2.5, 2.0, 1.5, 100, 50),
    ("large_gap_large_catchment", 4.0, 3.0, 2.0, 1.5, 100, 50),
    ("strict_competition", 3.0, 2.5, 2.25, 1.5, 100, 50),
]

def scenario_params(s):
    return dict(zip(("name","gap_km","catchment_km","site_min_gap_km",
        "anchor_max_distance_km","min_catchment_population","min_incremental_population"),s))

def evaluate_portfolio(ids, scenario):
    """Count each eligible census cell once, only for scenario-eligible sites."""
    covered = np.zeros(len(scenario["pop"]),dtype=bool)
    for oid in ids:
        cells = scenario["cells"].get(int(oid))
        if cells is not None: covered[cells]=True
    residents = int(scenario["pop"][covered].sum())
    return residents, residents / scenario["total"]

def robust_greedy(pool, scenarios, max_sites):
    """Greedy maximum mean coverage fraction over equal-weight scenarios.

    Candidate pool is the union of scenario-specific selected sites, not all
    possible sites; this is a reproducible restricted-pool approximation.
    """
    pool = sorted(set(map(int,pool)))
    covered = [np.zeros(len(s["pop"]),dtype=bool) for s in scenarios]
    def gain(oid):
        value=0.
        for k,s in enumerate(scenarios):
            ids=s["cells"].get(oid)
            if ids is not None:
                value += float(s["pop"][ids[~covered[k][ids]]].sum())/s["total"]
        return value/len(scenarios)
    heap=[(-gain(oid),oid) for oid in pool]
    heapq.heapify(heap)
    selected, records, objective=[],[],0.
    while heap and len(selected)<max_sites:
        bound,oid=heapq.heappop(heap)
        marginal=gain(oid)
        if marginal<=1e-14:
            continue
        if marginal < -bound-1e-12:
            heapq.heappush(heap,(-marginal,oid))
            continue
        for k,s in enumerate(scenarios):
            ids=s["cells"].get(oid)
            if ids is not None: covered[k][ids]=True
        selected.append(oid)
        objective+=marginal
        records.append({"settlement_osm_id":oid,"robust_rank":len(selected),
            "incremental_mean_scenario_coverage_pp":100*marginal,
            "cumulative_mean_scenario_coverage_percent":100*objective})
        if len(selected)%100==0:
            print(f"Robust portfolio: {len(selected):,} sites, mean scenario coverage {objective:.2%}",flush=True)
    if not selected: raise RuntimeError("No robust sites selected.")
    checked=np.mean([evaluate_portfolio(selected,s)[1] for s in scenarios])
    if abs(float(checked)-objective)>1e-8:
        raise RuntimeError("Robust portfolio coverage audit failed.")
    return selected,pd.DataFrame(records)

def run_scenario(params, anchors, pois, full_grid, max_sites):
    name=params["name"]
    print(f"Running scenario: {name}",flush=True)
    demand=full_grid.loc[full_grid.distance_grocery_km>=params["gap_km"]].reset_index(drop=True)
    if demand.empty: raise ValueError(f"No eligible population in {name}")
    candidates,cells,gains=build_candidates(anchors,pois,demand,
        params["catchment_km"],params["site_min_gap_km"],
        params["min_catchment_population"],params["anchor_max_distance_km"])
    ranked=greedy_choose(candidates,cells,gains,demand.population.to_numpy(),max_sites,
        params["min_incremental_population"])
    ids=ranked.settlement_osm_id.astype(int).tolist()
    lookup={int(oid):ix for oid,ix in zip(candidates.settlement_osm_id,cells)}
    pop=demand.population.to_numpy(dtype=np.int64)
    s={"name":name,"params":params,"pop":pop,"total":int(pop.sum()),
       "eligible_cells":len(demand),"cells":lookup,"selected":ids,
       "candidate_count":len(candidates)}
    residents,fraction=evaluate_portfolio(ids,s)
    if residents!=int(ranked.newly_covered_population.sum()):
        raise RuntimeError(f"Scenario coverage check failed: {name}")
    print(f"{name}: {len(candidates):,} candidates; {len(ids):,} sites; {residents:,} residents ({fraction:.2%})",flush=True)
    return s,ranked

def stability_frame(scenarios,anchors,max_sites):
    ranks=defaultdict(dict)
    for s in scenarios:
        for r,oid in enumerate(s["selected"],1): ranks[oid][s["name"]]=r
    items=[]
    for oid,rs in ranks.items():
        row={"settlement_osm_id":oid,"scenario_selected_count":len(rs),
             "scenario_selection_frequency":len(rs)/len(scenarios),
             "scenario_mean_penalized_rank":float(np.mean([rs.get(s["name"],max_sites+1) for s in scenarios])),
             "baseline_rank":rs.get("baseline")}
        row.update({f"rank_{s['name']}":rs.get(s["name"]) for s in scenarios})
        items.append(row)
    stability=pd.DataFrame(items).merge(anchors,on="settlement_osm_id",how="left",validate="one_to_one")
    if stability.settlement_name.isna().any(): raise RuntimeError("Selected site is missing from settlement cache.")
    return stability.sort_values(["scenario_selected_count","scenario_mean_penalized_rank","settlement_osm_id"],
                                 ascending=[False,True,True]).reset_index(drop=True)

def summarize(scenarios,baseline_ids,robust_ids,budgets,max_sites):
    rows=[]
    for n in budgets:
        for s in scenarios:
            b_res,b_frac=evaluate_portfolio(baseline_ids[:n],s)
            r_res,r_frac=evaluate_portfolio(robust_ids[:n],s)
            o_res,o_frac=evaluate_portfolio(s["selected"][:n],s)
            rows.append({"scenario":s["name"],"site_budget":n,"eligible_cells":s["eligible_cells"],
                "eligible_population":s["total"],"candidate_count":s["candidate_count"],
                "baseline_sites":min(n,len(baseline_ids)),"robust_sites":min(n,len(robust_ids)),
                "scenario_specific_sites":min(n,len(s["selected"])),
                "baseline_residents":b_res,"robust_residents":r_res,"scenario_specific_residents":o_res,
                "baseline_coverage_percent":100*b_frac,"robust_coverage_percent":100*r_frac,
                "scenario_specific_coverage_percent":100*o_frac,
                "robust_minus_baseline_pp":100*(r_frac-b_frac),
                "scenario_top_n_overlap_with_baseline":len(set(s["selected"][:n])&set(baseline_ids[:n]))})
    comparison=pd.DataFrame(rows)
    aggregates=[]
    for n,g in comparison.groupby("site_budget"):
        aggregates.append({"site_budget":int(n),
            "baseline_mean_coverage_percent":float(g.baseline_coverage_percent.mean()),
            "robust_mean_coverage_percent":float(g.robust_coverage_percent.mean()),
            "baseline_worst_scenario_percent":float(g.baseline_coverage_percent.min()),
            "robust_worst_scenario_percent":float(g.robust_coverage_percent.min()),
            "mean_improvement_pp":float(g.robust_minus_baseline_pp.mean())})
    return comparison,aggregates

def save_chart(comparison,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n=comparison.site_budget.max()
    d=comparison.loc[comparison.site_budget==n].copy()
    y=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(10,6),dpi=160)
    ax.barh(y-.19,d.baseline_coverage_percent,.36,label="Original baseline portfolio",color="#a0aec0")
    ax.barh(y+.19,d.robust_coverage_percent,.36,label="Multi-scenario portfolio",color="#0e8091")
    ax.set_yticks(y,labels=d.scenario.str.replace("_"," "))
    ax.invert_yaxis()
    ax.set_xlabel("Eligible population covered within each scenario (%)")
    ax.set_title(f"DorfBayes | Robust portfolio comparison ({n:,} site budget)",loc="left",weight="bold",pad=14)
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    for sp in ("top","right","left"): ax.spines[sp].set_visible(False)
    ax.legend(loc="lower right")
    fig.text(.1,.01,"Scenario assumptions are sensitivity tests, not calibrated probabilities.\nPopulation: Zensus 2022; Retail and settlements: © OpenStreetMap contributors, ODbL 1.0.",fontsize=8,color="#475569")
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(path,bbox_inches="tight");plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retail-dir",type=Path,default=Path("data/nationwide"))
    p.add_argument("--access-dir",type=Path,default=Path("data/accessibility"))
    p.add_argument("--locations-dir",type=Path,default=Path("data/locations"))
    p.add_argument("--out",type=Path,default=Path("data/robustness"))
    p.add_argument("--max-sites",type=int,default=1000)
    p.add_argument("--no-chart",action="store_true")
    args=p.parse_args()
    if args.max_sites<1: p.error("--max-sites must be positive")
    pois,report=load_pois(args.retail_dir)
    phase2=json.loads((args.locations_dir/"location_summary.json").read_text())
    if phase2.get("phase")!="2B": raise ValueError("Expected Phase 2B location summary")
    manifest=json.loads((args.locations_dir/"settlement_manifest.json").read_text())
    if manifest["sources"]!=source_identity(report) or set(manifest["place_types"])!=PLACE_TYPES:
        raise ValueError("Settlement cache does not correspond to the nationwide retail inventory.")
    anchors=pd.read_csv(args.locations_dir/"settlement_anchors.csv",low_memory=False)
    if len(anchors)!=manifest["settlement_count"] or anchors.settlement_osm_id.duplicated().any():
        raise ValueError("Invalid settlement cache.")
    full_grid,_=prepare_grid(args.access_dir,report,3.0)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"scenario_rankings").mkdir(exist_ok=True)
    scenarios=[]
    for config in SCENARIOS:
        params=scenario_params(config)
        s,ranked=run_scenario(params,anchors,pois,full_grid,args.max_sites)
        ranked.to_csv(args.out/"scenario_rankings"/(s["name"]+".csv"),index=False,float_format="%.6f")
        scenarios.append(s)
    baseline_ids=scenarios[0]["selected"]
    saved_baseline=pd.read_csv(args.locations_dir/"ranked_locations.csv")
    old= saved_baseline.settlement_osm_id.astype(int).tolist()
    baseline_reproduced=(baseline_ids==old[:len(baseline_ids)])
    if not baseline_reproduced:
        print("NOTE: recomputed baseline differs from the saved Phase 2B prefix. This may reflect different settings or serialization/tie handling. Comparisons use the recomputed baseline.",flush=True)
    stability=stability_frame(scenarios,anchors,args.max_sites)
    pool=stability.settlement_osm_id.tolist()
    print(f"Robust candidate pool: {len(pool):,} distinct sites selected in at least one scenario.",flush=True)
    print("Optimizing equal-weight mean scenario coverage...",flush=True)
    robust_ids,robust=robust_greedy(pool,scenarios,args.max_sites)
    robust=robust.merge(stability,on="settlement_osm_id",how="left",validate="one_to_one")
    stability.to_csv(args.out/"location_stability.csv",index=False,float_format="%.6f")
    robust.to_csv(args.out/"robust_ranked_locations.csv",index=False,float_format="%.6f")
    budgets=sorted(set([min(100,args.max_sites),min(500,args.max_sites),args.max_sites]))
    comparison,aggregates=summarize(scenarios,baseline_ids,robust_ids,budgets,args.max_sites)
    comparison.to_csv(args.out/"scenario_comparison.csv",index=False,float_format="%.6f")
    summary={"phase":"3A","method":"Equal-weight scenario sensitivity analysis and greedy mean-coverage portfolio optimization over union of selected scenario sites",
        "scenario_count":len(scenarios),"scenario_assumptions":[s["params"] for s in scenarios],
        "baseline_ranking_reproduced":baseline_reproduced,
        "union_selected_candidate_pool":len(pool),"robust_selected_sites":len(robust_ids),
        "sites_selected_in_all_scenarios":int((stability.scenario_selected_count==len(scenarios)).sum()),
        "sites_selected_in_majority_of_scenarios":int((stability.scenario_selected_count>len(scenarios)/2).sum()),
        "baseline_robust_overlap":len(set(baseline_ids)&set(robust_ids)),
        "portfolio_comparison":aggregates,
        "limitations":[
            "Scenario frequencies are sensitivity measures, not probability estimates or calibrated Bayesian uncertainty.",
            "Equal scenario weights are chosen for transparency; no empirical likelihood justifies them.",
            "Coverage normalized by each scenario's eligible population; scenarios have different denominators.",
            "Robust greedy optimization is restricted to a union of scenario-selected sites and is not a global optimum.",
            "No road-network validation, missing-store correction, cross-border competition or sales forecasts.",
            "Settlements are provisional candidate centres, not approved installation sites."]}
    (args.out/"robustness_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if not args.no_chart: save_chart(comparison,args.out/"robustness_comparison.png")
    print(json.dumps(summary,indent=2),flush=True)
    print(f"Finished. Outputs: {args.out}",flush=True)

if __name__=="__main__":
    main()
