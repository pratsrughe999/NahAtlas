"""DorfBayes Phase 6: illustrative single-site retail economics, not forecasts.

Run from project root: python -m src.economics
Evaluate both formats at each location in a 3x3 demand/cost scenario grid.
The defaults are editable research assumptions, not supplier quotes or
observed German commercial performance. No datasets are downloaded.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = "settlement_osm_id"
FORMATS = ("vending", "micro_store")
DEMANDS = ("low", "reference", "high")
COSTS = ("lean", "reference", "high")
DEFAULT = {
    "assumption_status": "Illustrative experimental assumptions; replace with supplier quotes and measured demand before any commercial use.",
    "currency": "EUR",
    "discount_rate": 0.05,
    "operating_days_per_year": 365,
    "formats": {
        "vending": {
            "horizon_years": 5,
            "demand": {
                "low": {"active_resident_fraction": 0.06, "visits_per_active_resident_month": 2, "net_basket_eur": 5},
                "reference": {"active_resident_fraction": 0.15, "visits_per_active_resident_month": 4, "net_basket_eur": 7},
                "high": {"active_resident_fraction": 0.25, "visits_per_active_resident_month": 6, "net_basket_eur": 9},
            },
            "cost": {
                "lean": {"setup_eur": 10000, "annual_fixed_cost_eur": 4000, "contribution_margin": 0.30, "max_daily_transactions": 70},
                "reference": {"setup_eur": 20000, "annual_fixed_cost_eur": 8000, "contribution_margin": 0.25, "max_daily_transactions": 100},
                "high": {"setup_eur": 35000, "annual_fixed_cost_eur": 14000, "contribution_margin": 0.20, "max_daily_transactions": 130},
            },
        },
        "micro_store": {
            "horizon_years": 7,
            "demand": {
                "low": {"active_resident_fraction": 0.08, "visits_per_active_resident_month": 2, "net_basket_eur": 12},
                "reference": {"active_resident_fraction": 0.20, "visits_per_active_resident_month": 4, "net_basket_eur": 18},
                "high": {"active_resident_fraction": 0.35, "visits_per_active_resident_month": 6, "net_basket_eur": 25},
            },
            "cost": {
                "lean": {"setup_eur": 45000, "annual_fixed_cost_eur": 20000, "contribution_margin": 0.30, "max_daily_transactions": 150},
                "reference": {"setup_eur": 90000, "annual_fixed_cost_eur": 40000, "contribution_margin": 0.25, "max_daily_transactions": 250},
                "high": {"setup_eur": 150000, "annual_fixed_cost_eur": 65000, "contribution_margin": 0.20, "max_daily_transactions": 400},
            },
        },
    },
}


def capital_recovery(rate, years):
    """Equivalent annual recovery of setup cost, assuming zero residual value."""
    if not np.isfinite(rate) or rate < 0 or not np.isfinite(years) or years <= 0:
        raise ValueError("Rate must be non-negative and horizon positive.")
    return 1/years if rate == 0 else rate / (-np.expm1(-years*np.log1p(rate)))


def validate(a):
    rate=float(a["discount_rate"])
    days=float(a["operating_days_per_year"])
    if not np.isfinite(days) or not 0 < days <= 366:
        raise ValueError("Operating days must be in (0,366].")
    if a["currency"] != "EUR":
        raise ValueError("Use EUR consistently.")
    for fmt in FORMATS:
        block=a["formats"][fmt]
        capital_recovery(rate,float(block["horizon_years"]))
        for name in DEMANDS:
            d=block["demand"][name]
            c,v,b=(float(d[k]) for k in ("active_resident_fraction",
                  "visits_per_active_resident_month","net_basket_eur"))
            if not np.isfinite([c,v,b]).all() or not 0 <= c <= 1 or v <= 0 or b <= 0:
                raise ValueError(f"Invalid demand assumptions: {fmt}/{name}")
        for name in COSTS:
            c=block["cost"][name]
            setup,fixed,margin,cap=(float(c[k]) for k in ("setup_eur","annual_fixed_cost_eur",
                                                       "contribution_margin","max_daily_transactions"))
            if not np.isfinite([setup,fixed,margin,cap]).all() or min(setup,fixed)<0 or not 0<margin<=1 or cap<=0:
                raise ValueError(f"Invalid cost assumptions: {fmt}/{name}")


def evaluate(population, demand, cost, rate, years, days):
    """All monetary results exclude VAT and income tax. Vectorized across sites."""
    pop=np.asarray(population,dtype=float)
    frac=float(demand["active_resident_fraction"])
    visits=float(demand["visits_per_active_resident_month"])*12
    basket=float(demand["net_basket_eur"])
    setup=float(cost["setup_eur"])
    fixed=float(cost["annual_fixed_cost_eur"])
    margin=float(cost["contribution_margin"])
    capacity=float(cost["max_daily_transactions"])*days
    annual_capital=setup*capital_recovery(rate,years)
    annual_cost=fixed+annual_capital
    requested=pop*frac*visits
    transactions=np.minimum(requested,capacity)
    revenue=transactions*basket
    contribution=revenue*margin
    operating=contribution-fixed
    surplus=operating-annual_capital
    required_revenue=annual_cost/margin
    required_transactions=required_revenue/basket
    required_capture=np.divide(required_transactions,pop*visits,
        out=np.full(pop.shape,np.nan),where=np.isfinite(pop)&(pop>0))
    required_capture=np.where(pop==0,np.inf,required_capture)
    valid=np.isfinite(pop)
    # Use a tiny tolerance for exact break-even under floating point arithmetic.
    covers=valid&(surplus>=-1e-8)
    return {
        "requested_annual_transactions":requested,
        "modeled_annual_transactions":transactions,
        "modeled_transactions_per_operating_day":transactions/days,
        "capacity_limited":valid&(requested>capacity),
        "modeled_annual_net_sales_eur":revenue,
        "annual_contribution_eur":contribution,
        "annual_operating_cash_surplus_eur":operating,
        "annualized_setup_cost_eur":annual_capital,
        "annual_economic_surplus_eur":surplus,
        "break_even_annual_net_sales_eur":required_revenue,
        "break_even_transactions_per_operating_day":required_transactions/days,
        "break_even_active_resident_fraction":required_capture,
        "break_even_possible_given_capacity":required_transactions<=capacity+1e-8,
        "break_even_possible_given_population_and_capacity":
            valid&(required_capture<=1+1e-8)&(required_transactions<=capacity+1e-8),
        "covers_modeled_annualized_costs":covers,
    }


def load_sites(directory, portfolio):
    name="robust_portfolio_format_screening.csv" if portfolio=="robust" else "all_portfolio_format_screening.csv"
    frame=pd.read_csv(directory/name,low_memory=False)
    required=[KEY,"settlement_name","latitude","longitude","robust_rank","baseline_rank",
              "evidence_level","screening_population","road_plus_unresolved_stress_population",
              "format_reference","scenario_selection_frequency"]
    missing=set(required)-set(frame.columns)
    if missing:
        raise ValueError(f"Missing Phase 5B fields: {sorted(missing)}")
    if frame.empty or frame[KEY].duplicated().any():
        raise ValueError("Missing or duplicated candidate locations.")
    for c in ["screening_population","road_plus_unresolved_stress_population"]:
        frame[c]=pd.to_numeric(frame[c],errors="raise")
        if (frame[c].notna() & (~np.isfinite(frame[c])|(frame[c]<0))).any():
            raise ValueError(f"Invalid {c}")
    evidence=frame.evidence_level
    valid=evidence.isin(["road_pilot_screened","euclidean_only"])
    if (frame.screening_population.notna()!=valid).any():
        raise ValueError("Unexpected inconsistency between evidence level and population.")
    stress=frame.road_plus_unresolved_stress_population
    if (stress.notna() & (~evidence.eq("road_pilot_screened") | (stress<frame.screening_population))).any():
        raise ValueError("Invalid road stress population.")
    if portfolio=="robust":
        if sorted(frame.robust_rank.tolist())!=list(range(1,len(frame)+1)):
            raise ValueError("Robust portfolio has incomplete ranks.")
    return frame


def run_grid(frame, a):
    meta=[KEY,"settlement_name","latitude","longitude","robust_rank","baseline_rank",
          "evidence_level","format_reference","screening_population",
          "road_plus_unresolved_stress_population","scenario_selection_frequency"]
    data=frame.loc[:,meta].copy()
    records=[]
    pop=data.screening_population.to_numpy(float)
    stress=data.road_plus_unresolved_stress_population.to_numpy(float)
    days=float(a["operating_days_per_year"])
    rate=float(a["discount_rate"])
    for fmt in FORMATS:
        block=a["formats"][fmt]
        for demand_name in DEMANDS:
            for cost_name in COSTS:
                d=block["demand"][demand_name]
                c=block["cost"][cost_name]
                horizon=float(block["horizon_years"])
                row=data.assign(format=fmt,demand_scenario=demand_name,cost_scenario=cost_name,
                                evidence_available=np.isfinite(pop),horizon_years=horizon,
                                **d,**c)
                for key,val in evaluate(pop,d,c,rate,horizon,days).items():
                    row[key]=val
                # A separate non-probabilistic extreme assumption; never included
                # in the 9 primary cases or mixed with Euclidean-only sites.
                alternative=evaluate(stress,d,c,rate,horizon,days)
                row["unresolved_stress_annual_economic_surplus_eur"]=alternative["annual_economic_surplus_eur"]
                row["unresolved_stress_changes_cost_coverage"]=(np.isfinite(stress)&
                    (row.covers_modeled_annualized_costs.to_numpy()!=alternative["covers_modeled_annualized_costs"]))
                records.append(row)
    return pd.concat(records,ignore_index=True)


def summarize_sites(frame, grid):
    """Wide one-row-per-site view with separate format-specific results."""
    out=frame.copy()
    for fmt in FORMATS:
        sub=grid.loc[grid.format.eq(fmt)]
        grouped=sub.groupby(KEY,sort=False)
        stats=grouped.agg(
            scenario_cases_meeting_annualized_costs=("covers_modeled_annualized_costs","sum"),
            scenario_cases_evaluated=("evidence_available","sum"),
            min_annual_economic_surplus_eur=("annual_economic_surplus_eur","min"),
            max_annual_economic_surplus_eur=("annual_economic_surplus_eur","max"),
            unresolved_stress_changed_cases=("unresolved_stress_changes_cost_coverage","sum"),
        )
        # Missing evidence is not equivalent to a failure in all scenarios.
        missing=stats.scenario_cases_evaluated.eq(0)
        stats["scenario_cases_meeting_annualized_costs"]=stats["scenario_cases_meeting_annualized_costs"].astype(float)
        stats.loc[missing,"scenario_cases_meeting_annualized_costs"]=np.nan
        ref=sub.loc[sub.demand_scenario.eq("reference")&sub.cost_scenario.eq("reference")].set_index(KEY)
        for col in ["annual_economic_surplus_eur","annual_operating_cash_surplus_eur",
                    "modeled_annual_net_sales_eur","modeled_transactions_per_operating_day",
                    "break_even_annual_net_sales_eur","break_even_transactions_per_operating_day",
                    "break_even_active_resident_fraction","covers_modeled_annualized_costs",
                    "unresolved_stress_changes_cost_coverage"]:
            stats["reference_"+col]=ref[col]
        stats["reference_covers_modeled_annualized_costs"]=stats["reference_covers_modeled_annualized_costs"].astype("boolean")
        stats.loc[missing,"reference_covers_modeled_annualized_costs"]=pd.NA
        stats["unresolved_stress_changed_cases"]=stats["unresolved_stress_changed_cases"].astype(float)
        stats.loc[missing,"unresolved_stress_changed_cases"]=np.nan
        stats=stats.add_prefix(fmt+"_")
        out=out.merge(stats,left_on=KEY,right_index=True,validate="one_to_one")
    v=out.vending_reference_annual_economic_surplus_eur.to_numpy(float)
    m=out.micro_store_reference_annual_economic_surplus_eur.to_numpy(float)
    valid=np.isfinite(v)&np.isfinite(m)
    v_ok=v>=-1e-8
    m_ok=m>=-1e-8
    out["reference_cost_coverage_comparison"]=np.select(
        [~valid,v_ok&m_ok,v_ok,m_ok],
        ["access_evidence_missing","both_formats_cover","vending_only_covers","micro_store_only_covers"],
        default="neither_format_covers")
    return out


def summary_report(out, grid, a, portfolio):
    result={}
    filters={
        "all_selected_sites":np.ones(len(out),bool),
        "road_pilot_screened":out.evidence_level.eq("road_pilot_screened"),
        "euclidean_only":out.evidence_level.eq("euclidean_only"),
    }
    for label,mask in filters.items():
        sites=out.loc[mask]
        subset=grid.loc[grid[KEY].isin(sites[KEY])]
        item={"locations":len(sites),"locations_with_population_evidence":int(sites.screening_population.notna().sum()),
              "reference_format_comparison":{str(k):int(v) for k,v in sites.reference_cost_coverage_comparison.value_counts().items()},
              "formats":{}}
        for fmt in FORMATS:
            sc=subset.loc[subset.format.eq(fmt)&subset.evidence_available]
            combos=[]
            for d in DEMANDS:
                for c in COSTS:
                    case=sc.loc[sc.demand_scenario.eq(d)&sc.cost_scenario.eq(c)]
                    n=len(case);yes=int(case.covers_modeled_annualized_costs.sum())
                    combos.append({"demand":d,"cost":c,"sites_evaluated":n,"sites_covering_modeled_costs":yes,
                                   "percent_covering_modeled_costs":100*yes/n if n else None})
            count=sites[fmt+"_scenario_cases_meeting_annualized_costs"]
            ref=sc.loc[sc.demand_scenario.eq("reference")&sc.cost_scenario.eq("reference")]
            item["formats"][fmt]={
                "sites_covering_costs_in_all_9_cases":int(count.eq(9).sum()),
                "sites_covering_costs_in_no_cases":int(count.eq(0).sum()),
                "sites_covering_costs_in_reference_case":int(ref.covers_modeled_annualized_costs.sum()),
                "reference_break_even_net_sales_eur":
                    float(ref.break_even_annual_net_sales_eur.iloc[0]) if len(ref) else None,
                "reference_break_even_transactions_per_operating_day":
                    float(ref.break_even_transactions_per_operating_day.iloc[0]) if len(ref) else None,
                "reference_unresolved_stress_changes_cost_coverage_sites":
                    int(ref.unresolved_stress_changes_cost_coverage.sum()),
                "scenario_combinations":combos,
            }
        result[label]=item
    return {"phase":"6","portfolio":portfolio,"method":"Cartesian grid of 3 demand x 3 cost scenarios per site and format; annualized setup costs with zero residual value",
            "assumption_status":a["assumption_status"],
            "scenario_count_per_format":9,"results":result,
            "limitations":[
                "All default parameters are hypothetical modeling choices, not vendor quotes, market averages, empirical demand or calibrated probabilities.",
                "Capture rate applies to modeled catchment residents, not actual users; no footfall data available.",
                "Costs include illustrative fixed operations and net contribution after variable costs; no site-specific rent, logistics, taxes, permits, inventory financing or working capital modeling.",
                "Assumes stationary annual demand and costs, zero residual value, and operating days as an input; no opening-hours feasibility check.",
                "Transaction capacity is a hypothetical cap, not measured equipment throughput.",
                "Only road pilot sites have modeled network access; the other sites use Euclidean screening.",
                "Road unresolved stress case assigns every unresolved resident to the catchment only as a sensitivity experiment, not an upper bound or a forecast.",
                "Catchments overlap, formats compete for the same residents, and site economics are evaluated independently; never sum these modeled sales or surpluses as portfolio income.",
                "Counts of cases covering costs describe scenario sensitivity, not probabilities of commercial success.",
                "No site approval, real-world profitability assessment or investment recommendation is made."
            ]}


def plot(report,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10.2,7.5),dpi=160,sharex=True,sharey=True)
    for i,evidence in enumerate(["road_pilot_screened","euclidean_only"]):
        for j,fmt in enumerate(FORMATS):
            ax=axes[i,j]
            item=report["results"][evidence]
            combos=item["formats"][fmt]["scenario_combinations"]
            matrix=np.array([np.nan if x["percent_covering_modeled_costs"] is None else x["percent_covering_modeled_costs"]
                             for x in combos]).reshape(3,3)
            im=ax.imshow(matrix,vmin=0,vmax=100,cmap="YlGn",aspect="auto")
            for ii in range(3):
                for jj in range(3):
                    v=matrix[ii,jj]
                    ax.text(jj,ii,"N/A" if np.isnan(v) else f"{v:.0f}%",
                            ha="center",va="center",color="white" if v>65 else "#162526",fontweight="bold")
            ax.set_title(fmt.replace("_"," ").title()+" | "+("road pilot" if i==0 else "Euclidean only")+f" (n={item['locations']})")
            ax.set_xticks(range(3),["Lean","Reference","High"])
            ax.set_yticks(range(3),["Low","Reference","High"])
            if i==1: ax.set_xlabel("Cost scenario")
            if j==0: ax.set_ylabel("Demand scenario")
    fig.suptitle("DorfBayes | Share of sites covering modeled annualized costs\nHypothetical scenarios • not probability estimates",fontweight="bold")
    fig.subplots_adjust(left=.12,right=.85,bottom=.09,top=.86,wspace=.18,hspace=.30)
    cax=fig.add_axes([.89,.17,.025,.62])
    fig.colorbar(im,cax=cax,label="Share of tested sites (%)")
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)


def self_test():
    validate(DEFAULT)
    assert capital_recovery(0,5)==.2
    d={"active_resident_fraction":.5,"visits_per_active_resident_month":1,"net_basket_eur":10}
    c={"setup_eur":1000,"annual_fixed_cost_eur":200,"contribution_margin":.5,"max_daily_transactions":100}
    r=evaluate(np.array([0,100,1000,np.nan]),d,c,0,5,365)
    assert np.allclose(r["modeled_annual_net_sales_eur"][:3],[0,6000,60000])
    assert np.allclose(r["annual_economic_surplus_eur"][:3],[-400,2600,29600])
    assert np.isclose(r["break_even_active_resident_fraction"][1],400/(.5*10*1200))
    assert np.isinf(r["break_even_active_resident_fraction"][0])
    assert np.isnan(r["annual_economic_surplus_eur"][3])
    assert r["covers_modeled_annualized_costs"].tolist()==[False,True,True,False]
    capacity=evaluate(np.array([1000]),d,{**c,"max_daily_transactions":.1},0,5,365)
    assert capacity["capacity_limited"][0] and not capacity["break_even_possible_given_capacity"]
    frame=pd.DataFrame({KEY:[1,2,3],"settlement_name":["A","B","C"],"latitude":[51.,52.,53.],
        "longitude":[10.,11.,12.],"robust_rank":[1,2,3],"baseline_rank":[1,2,3],
        "evidence_level":["road_pilot_screened","euclidean_only","road_pilot_unresolved"],
        "screening_population":[2000.,1400.,np.nan],"road_plus_unresolved_stress_population":[2500.,np.nan,np.nan],
        "format_reference":["micro_store_study","vending_study","requires_access_review"],
        "scenario_selection_frequency":[1.,.5,.3]})
    grid=run_grid(frame,DEFAULT)
    assert len(grid)==3*2*9
    out=summarize_sites(frame,grid)
    assert out.vending_scenario_cases_evaluated.tolist()==[9,9,0]
    assert np.isnan(out.vending_scenario_cases_meeting_annualized_costs.iloc[2])
    assert out.reference_cost_coverage_comparison.iloc[2]=="access_evidence_missing"
    report=summary_report(out,grid,DEFAULT,"robust")
    assert report["results"]["road_pilot_screened"]["locations"]==1
    assert len(report["results"]["euclidean_only"]["formats"]["vending"]["scenario_combinations"])==9
    print("Capital recovery, break-even, capacity, missing evidence, scenario grid and aggregation tests passed.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format-dir",type=Path,default=Path("data/format_screening"))
    p.add_argument("--out",type=Path,default=Path("data/economics"))
    p.add_argument("--portfolio",choices=["robust","all"],default="robust")
    p.add_argument("--assumptions",type=Path,help="Override default experimental parameters using JSON.")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    a=copy.deepcopy(DEFAULT) if args.assumptions is None else json.loads(args.assumptions.read_text())
    validate(a)
    frame=load_sites(args.format_dir,args.portfolio)
    print(f"Evaluating {len(frame):,} sites x 2 formats x 9 scenarios; assumptions are hypothetical.",flush=True)
    grid=run_grid(frame,a)
    out=summarize_sites(frame,grid)
    report=summary_report(out,grid,a,args.portfolio)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"economic_assumptions.json").write_text(json.dumps(a,indent=2)+"\n",encoding="utf-8")
    grid.to_csv(args.out/"site_economic_scenarios.csv",index=False,float_format="%.6f")
    out.to_csv(args.out/"site_economic_summary.csv",index=False,float_format="%.6f")
    out.loc[out.evidence_level.eq("road_pilot_screened")].to_csv(args.out/"road_pilot_economic_summary.csv",index=False,float_format="%.6f")
    (args.out/"economics_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    plot(report,args.out/"economic_scenario_sensitivity.png")
    for evidence,group in report["results"].items():
        print(f"\n{evidence}: {group['locations']} locations ({group['locations_with_population_evidence']} with access evidence)")
        print("Reference cost coverage:",group["reference_format_comparison"])
        for fmt,info in group["formats"].items():
            print(f"  {fmt}: reference {info['sites_covering_costs_in_reference_case']}, all 9 cases {info['sites_covering_costs_in_all_9_cases']}, none {info['sites_covering_costs_in_no_cases']}")
            if info["reference_break_even_net_sales_eur"] is not None:
                print(f"    reference break-even annual net sales EUR {info['reference_break_even_net_sales_eur']:,.0f}; transactions/operating day {info['reference_break_even_transactions_per_operating_day']:.1f}")
    print(f"\nFinished. Outputs: {args.out}")


if __name__=="__main__":
    main()
