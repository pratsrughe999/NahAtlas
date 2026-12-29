"""DorfBayes Phase 4A: spatial multi-fidelity Gaussian-process benchmark.

Target: published 100 m catchment-population estimate (not actual sales).
Low fidelity: same catchment estimated from 1 km census cells.
No new packages beyond numpy, pandas, scipy and matplotlib.
Run: python -m src.multifidelity
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import norm

MODELS=("coarse_direct","single_fidelity_gp","multi_fidelity_gp")
LEVELS=(0.50,0.80,0.95)

def spatial_folds(xy_m,block_km,n_folds):
    """Assign entire fixed spatial blocks to balanced, disjoint folds."""
    block=np.floor(xy_m/(block_km*1000)).astype(np.int64)
    keys=[tuple(x) for x in block]
    groups={}
    for i,k in enumerate(keys): groups.setdefault(k,[]).append(i)
    if len(groups)<n_folds: raise ValueError("Not enough distinct spatial blocks.")
    fold=np.full(len(xy_m),-1,dtype=int)
    load=np.zeros(n_folds,dtype=int)
    for key,ids in sorted(groups.items(),key=lambda a:(-len(a[1]),a[0])):
        k=int(np.argmin(load))
        fold[ids]=k;load[k]+=len(ids)
    assert (fold>=0).all() and sum(load)==len(xy_m)
    return fold,block

def buffered_split(xy,fold,heldout,buffer_km):
    test=np.flatnonzero(fold==heldout)
    possible=np.flatnonzero(fold!=heldout)
    nearest,_=cKDTree(xy[test]).query(xy[possible],workers=-1)
    keep=possible[nearest>=buffer_km*1000]
    return keep,test

def standardize(train,test):
    mean=train.mean(axis=0)
    std=train.std(axis=0)
    std=np.where(std<1e-8,1.,std)
    return (train-mean)/std,(test-mean)/std

def matern32(d,length):
    r=np.sqrt(3)*d/length
    return (1+r)*np.exp(-r)

def fit_predict_gp(x_train,x_test,low_train,low_test,high_train,multi,maxiter=35):
    """Empirical-Bayes GP; integrates Gaussian intercept and slope priors.

    Single fidelity: log(1+H) = train mean + b + delta(x) + eps.
    Multi fidelity:  log(1+H) = log(1+L) + b + a*z_L + delta(x) + eps.
    Here z_L is standardized log(1+L), and b,a~N(0,1).
    The stationary discrepancy delta has a Matern-3/2 covariance.
    Kernel and observation-noise parameters are fitted only on training labels.
    """
    xt,xs=standardize(np.asarray(x_train),np.asarray(x_test))
    yt=np.log1p(np.asarray(high_train,dtype=float))
    lt=np.log1p(np.asarray(low_train,dtype=float))
    ls=np.log1p(np.asarray(low_test,dtype=float))
    if multi:
        base_t=lt; base_s=ls
        center=float(lt.mean());scale=max(float(lt.std()),1e-8)
        zt=(lt-center)/scale;zs=(ls-center)/scale
    else:
        base_t=np.full(len(yt),float(yt.mean()))
        base_s=np.full(len(ls),float(yt.mean()))
        zt=np.zeros(len(yt));zs=np.zeros(len(ls));scale=1.
    target=yt-base_t
    dtt=cdist(xt,xt);dst=cdist(xs,xt)
    prior_train=np.ones((len(xt),len(xt)))+np.outer(zt,zt)
    prior_cross=np.ones((len(xs),len(xt)))+np.outer(zs,zt)
    def covariance(theta):
        amplitude,length,noise=np.exp(theta)
        k=amplitude**2*matern32(dtt,length)+prior_train
        k.flat[::len(k)+1]+=noise**2+1e-8
        return k
    def nll(theta):
        try:
            chol=cho_factor(covariance(theta),lower=True,check_finite=False)
            alpha=cho_solve(chol,target,check_finite=False)
            return float(.5*target@alpha+np.log(np.diag(chol[0])).sum()+.5*len(target)*np.log(2*np.pi))
        except (ValueError,np.linalg.LinAlgError): return 1e20
    spread=float(max(target.std(),.08))
    initial=np.log([min(max(spread,.05),3),1.,min(max(spread*.35,.04),2)])
    bounds=[(np.log(.025),np.log(5)),(np.log(.08),np.log(12)),(np.log(.02),np.log(3))]
    opt=minimize(nll,initial,method="L-BFGS-B",bounds=bounds,options={"maxiter":maxiter,"ftol":1e-7})
    # Even a bounded optimizer that reaches its iteration limit may provide a
    # valid likelihood improvement. Retain the best finite candidate.
    theta=min([initial,opt.x],key=nll)
    amp,length,noise=np.exp(theta)
    chol=cho_factor(covariance(theta),lower=True,check_finite=False)
    alpha=cho_solve(chol,target,check_finite=False)
    cross=amp**2*matern32(dst,length)+prior_cross
    mu=base_s+cross@alpha
    solved=cho_solve(chol,cross.T,check_finite=False)
    var=amp**2+1+zs**2+noise**2-np.einsum("ij,ji->i",cross,solved)
    sd=np.sqrt(np.maximum(var,1e-10))
    rho=float(1.+zt@alpha/scale) if multi else None
    info={"amplitude":float(amp),"length_scale":float(length),"noise_log_std":float(noise),
          "optimizer_success":bool(opt.success),"rho_posterior_mean":rho}
    if not (np.isfinite(mu).all() and np.isfinite(sd).all()):
        raise RuntimeError("GP prediction contains nonfinite values.")
    return mu,sd,info

def to_population(log_values):
    return np.expm1(np.clip(log_values,0,30))

def safe_metric_frame(meta,model,obs,mu,sd):
    pred=to_population(mu)
    result=meta.copy()
    result["model"]=model
    result["actual_population_100m"]=obs
    result["predicted_population_100m"]=pred
    result["absolute_error"]=np.abs(pred-obs)
    result["squared_error"]=(pred-obs)**2
    result["signed_error"]=pred-obs
    if sd is not None:
        log_obs=np.log1p(obs)
        result["negative_log_predictive_density_log_scale"]=.5*np.log(2*np.pi*sd**2)+.5*((log_obs-mu)/sd)**2
        for level in LEVELS:
            z=norm.ppf((1+level)/2)
            key=str(int(level*100))
            lower=to_population(mu-z*sd);upper=to_population(mu+z*sd)
            result[f"covered_{key}"]=((obs>=lower)&(obs<=upper)).astype(float)
            result[f"interval_width_{key}"]=upper-lower
            if level==.95:
                result["lower_95"]=lower;result["upper_95"]=upper
    return result

def metrics(group):
    rec={"observations":int(len(group)),
         "mae":float(group.absolute_error.mean()),
         "rmse":float(np.sqrt(group.squared_error.mean())),
         "mean_signed_error":float(group.signed_error.mean())}
    for level in LEVELS:
        k=str(int(level*100))
        if f"covered_{k}" in group and group[f"covered_{k}"].notna().any():
            rec[f"empirical_coverage_{k}"]=float(group[f"covered_{k}"].mean())
            rec[f"mean_interval_width_{k}"]=float(group[f"interval_width_{k}"].mean())
        else:
            rec[f"empirical_coverage_{k}"]=None
            rec[f"mean_interval_width_{k}"]=None
    col="negative_log_predictive_density_log_scale"
    rec["mean_nlpd_log_scale"]=float(group[col].mean()) if col in group and group[col].notna().any() else None
    return rec

def summarize(predictions,keys):
    rows=[]
    for key,g in predictions.groupby(keys,sort=True):
        if not isinstance(key,tuple): key=(key,)
        rows.append(dict(zip(keys,key))|metrics(g))
    return pd.DataFrame(rows)

def load_data(path):
    d=pd.read_csv(path,low_memory=False)
    need=["settlement_osm_id","settlement_name","active","easting_m","northing_m",
          "nearest_existing_grocery_km","potential_population_1km","potential_population_100m"]
    if not set(need).issubset(d): raise ValueError(f"Missing required fields: {set(need)-set(d)}")
    if d.settlement_osm_id.duplicated().any(): raise ValueError("Repeated settlement IDs.")
    active=d.active.astype(str).str.lower().isin({"true","1","yes"})
    d=d.loc[active,need].reset_index(drop=True)
    for n in need[3:]:
        d[n]=pd.to_numeric(d[n],errors="raise")
    if d.isna().any().any() or not np.isfinite(d[need[3:]].to_numpy()).all(): raise ValueError("Missing/nonfinite model inputs")
    if (d[["nearest_existing_grocery_km","potential_population_1km","potential_population_100m"]]<0).any().any():
        raise ValueError("Negative count or distance.")
    return d

def run_experiment(d,budgets,n_folds,block_km,buffer_km,repeats,seed,maxiter):
    xy=d[["easting_m","northing_m"]].to_numpy(float)
    # Both learned models receive exactly the same geographic covariates.
    x=np.column_stack([xy/1000,np.log1p(d.nearest_existing_grocery_km.to_numpy(float))])
    low=d.potential_population_1km.to_numpy(float)
    high=d.potential_population_100m.to_numpy(float)
    fold,block=spatial_folds(xy,block_km,n_folds)
    meta=d[["settlement_osm_id","settlement_name","easting_m","northing_m"]].copy()
    meta["spatial_block_e"]=block[:,0];meta["spatial_block_n"]=block[:,1]
    meta["population_1km"]=low
    parts=[];fits=[];fold_info=[]
    for f in range(n_folds):
        pool,test=buffered_split(xy,fold,f,buffer_km)
        if len(pool)<max(budgets):
            raise ValueError(f"Fold {f+1} has only {len(pool)} buffered training sites; lower --budgets.")
        nearest,_=cKDTree(xy[test]).query(xy[pool],workers=-1)
        fold_info.append({"fold":f+1,"test_sites":len(test),"buffered_training_pool":len(pool),
                          "minimum_train_test_separation_km":float(nearest.min()/1000)})
        print(f"Spatial fold {f+1}/{n_folds}: {len(test)} held-out sites; {len(pool)} training candidates.",flush=True)
        for rep in range(repeats):
            rng=np.random.default_rng(seed+1000*f+rep)
            order=rng.permutation(pool)
            for n in budgets:
                tr=order[:n]
                m=meta.iloc[test].reset_index(drop=True).copy()
                m["fold"]=f+1;m["repetition"]=rep+1;m["training_budget"]=n
                print(f"  repetition {rep+1}/{repeats}, {n} high-fidelity training labels",flush=True)
                parts.append(safe_metric_frame(m,"coarse_direct",high[test],np.log1p(low[test]),None))
                for multi,model in [(False,"single_fidelity_gp"),(True,"multi_fidelity_gp")]:
                    mu,sd,info=fit_predict_gp(x[tr],x[test],low[tr],low[test],high[tr],multi,maxiter)
                    parts.append(safe_metric_frame(m,model,high[test],mu,sd))
                    fits.append({"fold":f+1,"repetition":rep+1,"training_budget":n,"model":model}|info)
    return pd.concat(parts,ignore_index=True),pd.DataFrame(fits),fold_info

def plot_metrics(summary,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),dpi=160)
    style={"coarse_direct":("Coarse only","#75879b"),"single_fidelity_gp":("Single-fidelity GP","#c48636"),
           "multi_fidelity_gp":("Multi-fidelity GP","#087c8e")}
    for model,(label,color) in style.items():
        s=summary.loc[summary.model==model].sort_values("training_budget")
        ax.plot(s.training_budget,s.mae,marker="o",label=label,color=color,linewidth=2)
        if model!="coarse_direct":
            bx.plot(s.training_budget,s.empirical_coverage_95*100,marker="o",label=label,color=color,linewidth=2)
    bx.axhline(95,color="#64748b",linestyle="--",label="Nominal 95%")
    ax.set_ylabel("MAE (published population count)");bx.set_ylabel("Empirical 95% interval coverage (%)")
    ax.set_title("Held-out population estimation",weight="bold",loc="left")
    bx.set_title("Uncertainty coverage",weight="bold",loc="left")
    for a in (ax,bx):
        a.set_xlabel("100 m training labels");a.grid(alpha=.2)
        a.legend(frameon=False)
        for spine in ("top","right"):a.spines[spine].set_visible(False)
    bx.set_ylim(0,105)
    fig.text(.1,.015,"Spatial block holdout with geographic buffer; repeated training subsampling. Census-derived labels, not observed sales.",fontsize=8,color="#475569")
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(path,bbox_inches="tight");plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("data/resolution_validation/location_resolution_comparison.csv"))
    p.add_argument("--out",type=Path,default=Path("data/multifidelity"))
    p.add_argument("--budgets",type=int,nargs="+",default=[50,100,250])
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--block-km",type=float,default=100.)
    p.add_argument("--buffer-km",type=float,default=10.)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--maxiter",type=int,default=35)
    p.add_argument("--no-chart",action="store_true")
    args=p.parse_args()
    budgets=sorted(set(args.budgets))
    if min(budgets)<5 or args.folds<2 or args.repeats<1 or args.maxiter<1 or args.block_km<=0 or args.buffer_km<0:
        p.error("Invalid experiment configuration.")
    d=load_data(args.input)
    print(f"Loaded {len(d):,} paired 1 km and 100 m location estimates.",flush=True)
    pred,fits,folds=run_experiment(d,budgets,args.folds,args.block_km,args.buffer_km,args.repeats,args.seed,args.maxiter)
    summary=summarize(pred,["training_budget","model"])
    per_fold=summarize(pred,["training_budget","model","fold","repetition"])
    args.out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(args.out/"out_of_fold_predictions.csv",index=False,float_format="%.6f")
    fits.to_csv(args.out/"gp_fit_diagnostics.csv",index=False,float_format="%.6f")
    summary.to_csv(args.out/"benchmark_metrics.csv",index=False,float_format="%.6f")
    per_fold.to_csv(args.out/"fold_metrics.csv",index=False,float_format="%.6f")
    # Use JSON conversion to represent missing coarse-only interval metrics as null.
    metrics_json=json.loads(summary.to_json(orient="records"))
    fit_success=int(fits.optimizer_success.sum())
    report={"phase":"4A","target":"published 100 m gross eligible catchment population",
        "low_fidelity":"published 1 km gross eligible catchment population",
        "locations":len(d),"spatial_folds":folds,"block_km":args.block_km,
        "buffer_km":args.buffer_km,"high_fidelity_training_budgets":budgets,
        "repeats":args.repeats,"seed":args.seed,"learned_gp_fits":len(fits),
        "optimizer_success_count":fit_success,
        "models":{"coarse_direct":"direct 1 km count, no predictive interval",
                  "single_fidelity_gp":"GP learned from 100 m labels using location and distance covariates",
                  "multi_fidelity_gp":"log-autoregressive GP: coarse log-count prior mean plus Gaussian intercept, coarse slope adjustment and spatial discrepancy"},
        "metrics":metrics_json,"limitations":[
            "Fidelities are derived from the same census and OSM-based Euclidean model, not independent observations of commercial demand.",
            "Candidate sites were preselected by earlier pipelines; conclusions apply to this candidate pool, not all Germany.",
            "Spatial block folds and a geographic buffer reduce leakage but do not guarantee statistical independence.",
            "Intervals are conditional on fitted GP kernel parameters (empirical Bayes), not fully Bayesian hyperparameter posteriors.",
            "No calibration factors are fitted on test data; empirical coverage is evaluated out of fold.",
            "No road-network or purchasing-behaviour validation yet."]}
    (args.out/"multifidelity_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    if not args.no_chart: plot_metrics(summary,args.out/"multifidelity_benchmark.png")
    print(summary.to_string(index=False),flush=True)
    print(f"Finished. Outputs: {args.out}",flush=True)

if __name__=="__main__":
    main()
