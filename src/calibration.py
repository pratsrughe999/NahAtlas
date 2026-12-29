"""DorfBayes Phase 4B: spatial split calibration and simpler comparators.

Run: python -m src.calibration
Uses disjoint spatial training, calibration and test folds. Calibration is
empirical: spatial dependence limits formal exchangeability guarantees.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm

if __package__:
    from .multifidelity import load_data, spatial_folds, fit_predict_gp, to_population
else:
    from multifidelity import load_data, spatial_folds, fit_predict_gp, to_population

LEVELS=(0.50,0.80,0.95)
SIMPLE=("coarse_direct","coarse_median_correction","coarse_log_linear")
GP_MODELS=("single_fidelity_gp","multi_fidelity_gp")
MODELS=SIMPLE+GP_MODELS

def separate_roles(xy,fold,test_fold,cal_fold,buffer_km):
    """Use independent block roles, excluding sites near other roles."""
    test=np.flatnonzero(fold==test_fold)
    cal=np.flatnonzero(fold==cal_fold)
    train=np.flatnonzero((fold!=test_fold)&(fold!=cal_fold))
    if not len(test) or not len(cal) or not len(train):
        raise ValueError("Empty spatial role.")
    d,_=cKDTree(xy[test]).query(xy[cal],workers=-1)
    cal=cal[d>=buffer_km*1000]
    if not len(cal): raise ValueError("No calibration sites after geographic exclusion.")
    exclusion=np.concatenate([test,cal])
    d,_=cKDTree(xy[exclusion]).query(xy[train],workers=-1)
    train=train[d>=buffer_km*1000]
    if not len(train): raise ValueError("No training sites after geographic exclusion.")
    assert not set(train)&set(cal) and not set(train)&set(test) and not set(cal)&set(test)
    return train,cal,test

def conformal_quantile(scores,level):
    scores=np.asarray(scores,dtype=float)
    if not len(scores) or not np.isfinite(scores).all(): raise ValueError("Invalid calibration scores.")
    k=int(math.ceil((len(scores)+1)*level-1e-12))
    if k>len(scores): raise ValueError("Calibration budget insufficient for requested finite interval.")
    return float(np.partition(scores,k-1)[k-1])

def simple_log_prediction(model,lo_train,hi_train,lo_out):
    x=np.log1p(lo_train);y=np.log1p(hi_train);z=np.log1p(lo_out)
    if model=="coarse_direct": return z
    if model=="coarse_median_correction": return z+float(np.median(y-x))
    if model=="coarse_log_linear":
        if x.std()<1e-10: return np.full(len(z),float(y.mean()))
        design=np.column_stack([np.ones(len(x)),x])
        beta=np.linalg.lstsq(design,y,rcond=None)[0]
        return beta[0]+beta[1]*z
    raise ValueError(model)

def make_predictions(meta,model,truth_cal,truth_test,mu_cal,mu_test,sd_cal=None,sd_test=None):
    """Calibrate normalized log residuals on calibration labels only."""
    gp=sd_cal is not None
    sc=np.maximum(sd_cal,1e-8) if gp else np.ones(len(mu_cal))
    st=np.maximum(sd_test,1e-8) if gp else np.ones(len(mu_test))
    scores=np.abs(np.log1p(truth_cal)-mu_cal)/sc
    out=meta.copy()
    out["model"]=model
    out["actual_population_100m"]=truth_test
    point=to_population(mu_test)
    out["predicted_population_100m"]=point
    error=point-truth_test
    out["absolute_error"]=np.abs(error);out["squared_error"]=error**2;out["signed_error"]=error
    quantiles={}
    for level in LEVELS:
        key=str(int(level*100))
        q=conformal_quantile(scores,level)
        quantiles[f"calibration_multiplier_{key}"]=q
        lower=to_population(mu_test-q*st);upper=to_population(mu_test+q*st)
        out[f"cal_covered_{key}"]=((truth_test>=lower)&(truth_test<=upper)).astype(float)
        out[f"cal_width_{key}"]=upper-lower
        if key=="95":out["cal_lower_95"]=lower;out["cal_upper_95"]=upper
        if gp:
            z=norm.ppf((1+level)/2)
            lower=to_population(mu_test-z*st);upper=to_population(mu_test+z*st)
            out[f"raw_covered_{key}"]=((truth_test>=lower)&(truth_test<=upper)).astype(float)
            out[f"raw_width_{key}"]=upper-lower
            if key=="95":out["raw_lower_95"]=lower;out["raw_upper_95"]=upper
        else:
            out[f"raw_covered_{key}"]=np.nan;out[f"raw_width_{key}"]=np.nan
    return out,quantiles

def aggregate(pred,keys):
    rows=[]
    for key,g in pred.groupby(keys,sort=True):
        if not isinstance(key,tuple):key=(key,)
        r=dict(zip(keys,key))
        r.update(observations=len(g),mae=float(g.absolute_error.mean()),
                 rmse=float(np.sqrt(g.squared_error.mean())),mean_signed_error=float(g.signed_error.mean()))
        for level in LEVELS:
            k=str(int(level*100))
            for prefix in ("raw","cal"):
                for metric in ("covered","width"):
                    c=f"{prefix}_{metric}_{k}"
                    r[c]=float(g[c].mean()) if g[c].notna().any() else None
        rows.append(r)
    return pd.DataFrame(rows)

def run(d,budgets,n_folds,block_km,buffer_km,cal_budget,repeats,seed,maxiter):
    xy=d[["easting_m","northing_m"]].to_numpy(dtype=float)
    x=np.column_stack([xy/1000,np.log1p(d.nearest_existing_grocery_km.to_numpy(float))])
    low=d.potential_population_1km.to_numpy(float)
    high=d.potential_population_100m.to_numpy(float)
    fold,block=spatial_folds(xy,block_km,n_folds)
    parts=[];cal_rows=[];roles=[]
    for f in range(n_folds):
        cf=(f+1)%n_folds
        train_pool,cal_pool,test=separate_roles(xy,fold,f,cf,buffer_km)
        if len(train_pool)<max(budgets) or len(cal_pool)<cal_budget:
            raise ValueError(f"Fold {f+1}: {len(train_pool)} train / {len(cal_pool)} calibration candidates. Reduce budgets or buffer.")
        roles.append({"test_fold":f+1,"calibration_fold":cf+1,
                      "test_sites":len(test),"training_pool":len(train_pool),"calibration_pool":len(cal_pool)})
        print(f"Test fold {f+1}/{n_folds}: {len(test)} tests, {len(train_pool)} training and {len(cal_pool)} calibration candidates.",flush=True)
        for rep in range(repeats):
            rng=np.random.default_rng(seed+1000*f+rep)
            train_order=rng.permutation(train_pool)
            ci=rng.permutation(cal_pool)[:cal_budget]
            eval_ids=np.concatenate([ci,test])
            for n in budgets:
                tr=train_order[:n]
                m=d.iloc[test][["settlement_osm_id","settlement_name"]].reset_index(drop=True).copy()
                m["test_fold"]=f+1;m["calibration_fold"]=cf+1;m["repetition"]=rep+1
                m["training_budget"]=n;m["calibration_budget"]=cal_budget
                m["population_1km"]=low[test]
                print(f"  repetition {rep+1}/{repeats}: {n} train + {cal_budget} separate calibration labels",flush=True)
                for model in MODELS:
                    info={}
                    if model in SIMPLE:
                        mu=simple_log_prediction(model,low[tr],high[tr],low[eval_ids])
                        sd=None
                    else:
                        mu,sd,info=fit_predict_gp(x[tr],x[eval_ids],low[tr],low[eval_ids],high[tr],
                                                 model=="multi_fidelity_gp",maxiter)
                    split=len(ci)
                    pred,qs=make_predictions(m,model,high[ci],high[test],mu[:split],mu[split:],
                                            None if sd is None else sd[:split],None if sd is None else sd[split:])
                    parts.append(pred)
                    cal_rows.append({"test_fold":f+1,"calibration_fold":cf+1,"repetition":rep+1,
                        "training_budget":n,"calibration_budget":cal_budget,"model":model}|qs|info)
    return pd.concat(parts,ignore_index=True),pd.DataFrame(cal_rows),roles

def plot_summary(summary,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n=int(summary.training_budget.max())
    s=summary.loc[summary.training_budget==n].copy()
    label={"coarse_direct":"Coarse","coarse_median_correction":"Median correction",
           "coarse_log_linear":"Log-linear","single_fidelity_gp":"Single GP","multi_fidelity_gp":"Multi GP"}
    names=[label[x] for x in s.model];x=np.arange(len(s))
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.3),dpi=160)
    a.bar(x,s.mae,color="#167c8a");a.set_ylabel("Held-out MAE (residents)")
    a.set_title("Point accuracy",loc="left",weight="bold")
    b.bar(x-.18,s.cal_covered_95*100,.36,label="Calibrated",color="#167c8a")
    b.bar(x+.18,s.raw_covered_95*100,.36,label="Uncalibrated GP",color="#9aa9be")
    b.axhline(95,ls="--",color="#b45309",label="Nominal 95%")
    b.set_ylim(0,105);b.set_ylabel("95% interval coverage (%)");b.set_title("Predictive interval coverage",loc="left",weight="bold")
    b.legend(frameon=False,loc="lower right")
    for ax in (a,b):
        ax.set_xticks(x,names,rotation=25,ha="right")
        ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
        for spine in ("top","right"):ax.spines[spine].set_visible(False)
    fig.suptitle(f"DorfBayes | Separate spatial calibration ({n} training labels)",weight="bold")
    fig.text(.08,.015,"Test regions are held out from both fitting and calibration. Spatial dependence limits conformal guarantees.",
             fontsize=8,color="#475569")
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(path,bbox_inches="tight");plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("data/resolution_validation/location_resolution_comparison.csv"))
    p.add_argument("--out",type=Path,default=Path("data/calibration"))
    p.add_argument("--budgets",type=int,nargs="+",default=[100,250])
    p.add_argument("--calibration-budget",type=int,default=100)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--block-km",type=float,default=100.)
    p.add_argument("--buffer-km",type=float,default=10.)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--maxiter",type=int,default=35)
    p.add_argument("--no-chart",action="store_true")
    args=p.parse_args()
    budgets=sorted(set(args.budgets))
    if min(budgets)<5 or args.calibration_budget<20 or args.folds<3 or args.repeats<1 or args.maxiter<1 or args.block_km<=0 or args.buffer_km<0:
        p.error("Invalid experiment configuration (95% calibration requires at least 20 calibration labels).")
    d=load_data(args.input)
    print(f"Loaded {len(d):,} paired location estimates.",flush=True)
    pred,cal,roles=run(d,budgets,args.folds,args.block_km,args.buffer_km,args.calibration_budget,args.repeats,args.seed,args.maxiter)
    result=aggregate(pred,["training_budget","model"])
    folds=aggregate(pred,["training_budget","model","test_fold","repetition"])
    args.out.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.out/"calibrated_benchmark.csv",index=False,float_format="%.6f")
    folds.to_csv(args.out/"calibration_fold_metrics.csv",index=False,float_format="%.6f")
    cal.to_csv(args.out/"calibration_diagnostics.csv",index=False,float_format="%.6f")
    pred.to_csv(args.out/"calibrated_test_predictions.csv",index=False,float_format="%.6f")
    summary={"phase":"4B","method":"Spatial train/calibration/test block roles with buffer; split residual interval calibration on log population",
        "sites":len(d),"training_budgets":budgets,"calibration_budget":args.calibration_budget,
        "total_high_fidelity_label_budgets":[n+args.calibration_budget for n in budgets],
        "repetitions":args.repeats,"block_km":args.block_km,"buffer_km":args.buffer_km,"spatial_roles":roles,
        "metrics":json.loads(result.to_json(orient="records")),
        "limitations":["Calibration labels are extra high-resolution labels beyond the fitting budget.",
            "Spatially grouped and buffered test sites do not guarantee exchangeability; observed coverage is an empirical result.",
            "The target is a derived census catchment count, not observed customer demand.",
            "Two repeated experiments reuse test sites; pooled observations are not independent.",
            "Simple comparators have calibrated intervals but no raw GP intervals.",
            "GP predictions condition on fitted kernel parameters; no road-network ground truth yet."]}
    (args.out/"calibration_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    if not args.no_chart:plot_summary(result,args.out/"calibration_comparison.png")
    print(result[["training_budget","model","mae","rmse","raw_covered_95","cal_covered_95","cal_width_95"]].to_string(index=False),flush=True)
    print(f"Finished. Outputs: {args.out}",flush=True)

if __name__=="__main__":
    main()
