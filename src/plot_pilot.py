"""Plot actual mapped POI coordinates; no background geographic boundaries."""
import argparse
import csv
from collections import Counter
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with args.input.open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    cats=[
        ("general_or_kiosk","General store or kiosk","#9699ad",1.5),
        ("specialist_food","Specialist food shop","#bca22f",2),
        ("convenience_grocery","Convenience / grocery","#01a69a",3),
        ("food_vending","Food vending machine","#f2783d",5),
        ("supermarket","Supermarket","#234fba",5),
    ]
    counts=Counter(r["category"] for r in rows)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,ax=plt.subplots(figsize=(11,8),dpi=150)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#edf2f7")
    for cat,label,color,size in cats:
        group=[r for r in rows if r["category"]==cat]
        ax.scatter([float(r["longitude"]) for r in group],[float(r["latitude"]) for r in group],s=size,c=color,alpha=.65,linewidths=0,label=f"{label} ({counts[cat]:,})")
    ax.set_aspect(1/0.602)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.grid(alpha=.21)
    ax.legend(loc="lower left",frameon=True,markerscale=2.6)
    fig.text(.12,.955,"DORFBAYES  /  PHASE 1",color="#475569",weight="bold",size=10)
    fig.text(.12,.914,"Mapped grocery access points",color="#111827",weight="bold",size=22)
    fig.text(.12,.882,f"{len(rows):,} OSM objects · Brandenburg, Mecklenburg-Vorpommern and Schleswig-Holstein extracts",size=10,color="#475569")
    fig.text(.12,.035,"© OpenStreetMap contributors · ODbL 1.0 · Geofabrik extracts\nPoint distribution only; no verified store counts, state borders, or demand predictions.",fontsize=9,color="#475569")
    fig.subplots_adjust(top=.85,bottom=.12,left=.12,right=.94)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,bbox_inches="tight",pad_inches=.25)
if __name__=="__main__":main()
