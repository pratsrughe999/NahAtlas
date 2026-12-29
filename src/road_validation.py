"""DorfBayes Phase 5A: local directed road-network accessibility pilot.

Run from project root: python -m src.road_validation
Uses existing OSM extracts and 100 m census ZIP; downloads nothing.
Distances are approximate motor-vehicle network lengths, not travel times.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import osmium
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

if __package__:
    from .accessibility import load_pois
    from .locations import source_identity
    from .resolution_validation import stream_fine
else:
    from accessibility import load_pois
    from locations import source_identity
    from resolution_validation import stream_fine

KEY = "settlement_osm_id"
TILE = 0.05
ROAD_TYPES = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary",
    "primary_link", "secondary", "secondary_link", "tertiary",
    "tertiary_link", "unclassified", "residential", "living_street", "service",
}
NO_SNAP = {"motorway", "motorway_link", "trunk", "trunk_link"}
RESTRICTED = {"no", "private", "agricultural", "forestry", "emergency", "permit",
              "delivery", "military", "customers_only"}


def road_direction(tags):
    """Return 0 for two-way, 1/-1 for allowed direction, None for excluded."""
    kind = tags.get("highway", "")
    if kind not in ROAD_TYPES or tags.get("area", "") == "yes":
        return None
    for tag in ("motorcar", "motor_vehicle", "vehicle", "access"):
        value = tags.get(tag, "")
        if value:
            if value in RESTRICTED:
                return None
            break
    value = tags.get("oneway:motor_vehicle", tags.get("oneway", ""))
    if value in {"-1", "reverse"}:
        return -1
    if value in {"yes", "true", "1"}:
        return 1
    if value in {"no", "false", "0"}:
        return 0
    if value in {"reversible", "alternating"}:
        return None
    if kind == "motorway" or tags.get("junction", "") in {"roundabout", "circular"}:
        return 1
    return 0


def tiles_for_sites(lonlat, radius_km):
    """Conservative rectangular windows, rounded out to coarse tiles."""
    result = set()
    for lon, lat in lonlat:
        dy = radius_km / 109.0
        dx = radius_km / (109.0 * max(0.35, math.cos(math.radians(lat+dy))))
        for x in range(math.floor((lon-dx)/TILE), math.floor((lon+dx)/TILE)+1):
            for y in range(math.floor((lat-dy)/TILE), math.floor((lat+dy)/TILE)+1):
                result.add((x, y))
    return result


def box_overlaps(box, tiles):
    if not box.valid():
        return True
    x0, x1 = math.floor(box.bottom_left.lon/TILE), math.floor(box.top_right.lon/TILE)
    y0, y1 = math.floor(box.bottom_left.lat/TILE), math.floor(box.top_right.lat/TILE)
    return any(x0-1 <= x <= x1+1 and y0-1 <= y <= y1+1 for x,y in tiles)


def extract_graph(raw_dir, sources, tiles):
    nodes = {}
    edges = set()
    snap_nodes = set()
    used = []
    for source in sources:
        region = source["extract"]
        path = raw_dir / f"{region}.osm.pbf"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; retain the original Phase 1 extracts.")
        if path.stat().st_size != source["size_bytes"]:
            raise ValueError(f"Raw extract size changed: {path}")
        with osmium.io.Reader(str(path)) as reader:
            header = reader.header()
            overlap = box_overlaps(header.box(), tiles)
            stamp = header.get("osmosis_replication_timestamp")
        if source.get("replication_timestamp") and stamp != source["replication_timestamp"]:
            raise ValueError(f"Raw extract timestamp changed: {path}")
        if not overlap:
            continue

        class Roads(osmium.SimpleHandler):
            def way(self, way):
                direction = road_direction(way.tags)
                if direction is None:
                    return
                can_snap = way.tags.get("highway") not in NO_SNAP
                prev = None
                for n in way.nodes:
                    if not n.location.valid():
                        prev = None
                        continue
                    lon, lat = n.location.lon, n.location.lat
                    cur = (int(n.ref), lon, lat,
                           (math.floor(lon/TILE), math.floor(lat/TILE)) in tiles)
                    if prev is not None and (prev[3] or cur[3]) and prev[0] != cur[0]:
                        a,b = prev[0],cur[0]
                        nodes[a] = prev[1:3]
                        nodes[b] = cur[1:3]
                        if can_snap:
                            snap_nodes.update((a,b))
                        if direction != -1:
                            edges.add((a,b))
                        if direction != 1:
                            edges.add((b,a))
                    prev = cur

        print(f"Reading roads in {region} (local windows only)...", flush=True)
        processor = Roads()
        processor.apply_file(str(path), locations=True, idx="flex_mem",
                             filters=[osmium.filter.TagFilter(
                                 *[("highway", kind) for kind in sorted(ROAD_TYPES)])])
        used.append(region)
        print(f"  Graph so far: {len(nodes):,} vertices, {len(edges):,} directed edges",
              flush=True)
    if not edges or not snap_nodes:
        raise ValueError("No usable road graph extracted.")
    node_ids = sorted(nodes)
    index = {oid:i for i,oid in enumerate(node_ids)}
    lonlat = np.asarray([nodes[oid] for oid in node_ids], dtype=float)
    transform = Transformer.from_crs(4326,3035,always_xy=True)
    xy = np.column_stack(transform.transform(lonlat[:,0],lonlat[:,1]))
    links = np.asarray([(index[a], index[b]) for a,b in edges],dtype=np.int64)
    lengths = np.maximum(0.01, np.linalg.norm(xy[links[:,0]]-xy[links[:,1]],axis=1))
    graph = coo_matrix((lengths,(links[:,0],links[:,1])),
                       shape=(len(nodes),len(nodes))).tocsr()
    snap_indices = np.asarray([index[oid] for oid in sorted(snap_nodes)],dtype=np.int64)
    return graph, xy, snap_indices, used


def snap(points, xy, snap_indices, max_distance_m):
    tree = cKDTree(xy[snap_indices])
    dist, local = tree.query(points, distance_upper_bound=max_distance_m, workers=-1)
    indices = np.full(len(points), -1, dtype=np.int64)
    valid = np.isfinite(dist)
    indices[valid] = snap_indices[local[valid]]
    return indices, dist


def distance_to_stores(reverse_graph, store_nodes, store_offsets, max_distance_m):
    """Multi-source shortest paths, including the straight store snap offset."""
    n = reverse_graph.shape[0]
    valid = store_nodes >= 0
    if not valid.any():
        return np.full(n, np.inf)
    best = np.full(n, np.inf)
    np.minimum.at(best, store_nodes[valid], store_offsets[valid])
    indices = np.flatnonzero(np.isfinite(best))
    g = reverse_graph.tocoo()
    full = coo_matrix((np.concatenate((g.data,np.maximum(best[indices],0.01))),
                       (np.concatenate((g.row,np.full(len(indices),n))),
                        np.concatenate((g.col,indices)))),
                      shape=(n+1,n+1)).tocsr()
    return dijkstra(full, directed=True, indices=n, limit=max_distance_m)[:n]


def at_points(distance, indices, offsets):
    result = np.full(len(indices),np.inf)
    valid = indices >= 0
    result[valid] = distance[indices[valid]] + offsets[valid]
    return result


def assess(sites, fine, groceries, graph, xy, snap_indices, gap_km,
           catchment_km, max_snap_m, max_route_km):
    reverse = graph.T.tocsr()
    coords = lambda frame: frame[["easting_m","northing_m"]].to_numpy(float)
    site_xy,cell_xy,store_xy = coords(sites),coords(fine),coords(groceries)
    g_tree = cKDTree(store_xy)
    cell_tree = cKDTree(cell_xy)
    cell_euclid = g_tree.query(cell_xy,workers=-1)[0]
    site_euclid = g_tree.query(site_xy,workers=-1)[0]
    si,sd = snap(site_xy,xy,snap_indices,max_snap_m)
    ci,cd = snap(cell_xy,xy,snap_indices,max_snap_m)
    gi,gd = snap(store_xy,xy,snap_indices,max_snap_m)
    nearest = distance_to_stores(reverse,gi,gd,max_route_km*1000)
    existing = at_points(nearest,ci,cd)
    existing[existing>max_route_km*1000] = np.inf
    anchor_dist = at_points(nearest,si,sd)
    anchor_dist[anchor_dist>max_route_km*1000] = np.inf
    gap = gap_km*1000
    radius = catchment_km*1000
    # An unsnapped store nearby could undermine an apparent access gap.
    if (gi<0).any():
        unsnapped = cKDTree(store_xy[gi<0])
        near_unsnapped = unsnapped.query(cell_xy,workers=-1)[0] < gap
        anchor_unsnapped = unsnapped.query(site_xy,workers=-1)[0] < gap
    else:
        near_unsnapped = np.zeros(len(fine),bool)
        anchor_unsnapped = np.zeros(len(sites),bool)
    known_gap = np.isfinite(existing) & (existing>=gap) & ~near_unsnapped
    unknown_gap = ~np.isfinite(existing) | ((existing>=gap)&near_unsnapped)
    population = fine.population.to_numpy(np.int64)
    covered = np.zeros(len(fine),bool)
    unknown_union = np.zeros(len(fine),bool)
    records = []
    for k,row in enumerate(sites.to_dict("records")):
        local = np.asarray(cell_tree.query_ball_point(site_xy[k],radius),dtype=np.int64)
        euclidean_population = int(population[local[cell_euclid[local]>=gap]].sum())
        out={**row, "nearest_grocery_euclidean_km":site_euclid[k]/1000,
             "nearest_grocery_road_km": (anchor_dist[k]/1000 if np.isfinite(anchor_dist[k]) else np.nan),
             "anchor_gap_status": ("unknown" if (not np.isfinite(anchor_dist[k]) or
                                  (anchor_dist[k]>=gap and anchor_unsnapped[k]))
                                  else ("gap" if anchor_dist[k]>=gap else "within_threshold")),
             "anchor_snap_m":sd[k] if np.isfinite(sd[k]) else np.nan,
             "fine_euclidean_eligible_population":euclidean_population,
             "local_fine_population":int(population[local].sum())}
        if si[k] < 0:
            confirmed = np.empty(0,dtype=np.int64)
            unknown = local
            out.update({"network_status":"anchor_unsnapped",
                        "network_eligible_population":np.nan,
                        "network_reachable_population":np.nan})
        else:
            to_anchor = dijkstra(reverse,directed=True,indices=int(si[k]),limit=radius)
            valid_cells = ci[local]>=0
            route = at_points(to_anchor,ci[local],cd[local])+sd[k]
            reachable = np.isfinite(route)&(route<=radius)
            confirmed = local[reachable & known_gap[local]]
            # Unknown existing-store access, unsnapped origins, or no directed path
            # found within the route window. Do not count as eligible.
            unknown = local[(~valid_cells) | ((~np.isfinite(route)) & (cell_euclid[local]>=gap))
                            | (reachable & unknown_gap[local])]
            out.update({"network_status":"evaluated",
                        "network_eligible_population":int(population[confirmed].sum()),
                        "network_reachable_population":int(population[local[reachable]].sum())})
        fresh=confirmed[~covered[confirmed]]
        covered[confirmed]=True
        unknown_union[unknown]=True
        out.update({"unknown_local_population":int(population[unknown].sum()),
                    "incremental_confirmed_population":int(population[fresh].sum()),
                    "cumulative_confirmed_population":int(population[covered].sum())})
        records.append(out)
        print(f"Site {k+1}/{len(sites)}: {row['settlement_name']} — "
              f"network-screened eligible {out['network_eligible_population']}, "
              f"unknown {out['unknown_local_population']}",flush=True)
    return pd.DataFrame(records), {
        "unique_network_screened_eligible_population":int(population[covered].sum()),
        "unique_unknown_local_population_not_already_counted":int(population[unknown_union&~covered].sum()),
        "local_census_cells":int(len(fine)),
        "local_census_population_within_euclidean_candidate_radii":int(population.sum()),
        "local_census_population_unsnapped":int(population[ci<0].sum()),
        "anchors_snapped":int((si>=0).sum()),
        "grocery_pois_snapped_in_graph_windows":int((gi>=0).sum()),
    }


def chart(results,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x=np.arange(len(results))
    fig,ax=plt.subplots(figsize=(max(10,len(x)*.43),5),dpi=150)
    ax.bar(x-.2,results.fine_euclidean_eligible_population,width=.4,label="100 m Euclidean")
    ax.bar(x+.2,results.network_eligible_population,width=.4,label="Road-network screened")
    ax.set_xticks(x,results.robust_rank.astype(str),rotation=45)
    ax.set_xlabel("Original robust portfolio rank")
    ax.set_ylabel("Potential resident population (not customers)")
    ax.set_title("DorfBayes — road-distance pilot")
    ax.legend()
    ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def self_test():
    assert road_direction({"highway":"residential","oneway":"-1"}) == -1
    assert road_direction({"highway":"service","access":"private"}) is None
    assert road_direction({"highway":"motorway"}) == 1
    graph=csr_matrix(([100.,200.],([0,1],[1,2])),shape=(4,4))
    d=distance_to_stores(graph.T.tocsr(),np.array([2]),np.array([15.]),1000.)
    assert np.allclose(d[:3],[315.,215.,15.]) and np.isinf(d[3])
    d=distance_to_stores(graph.T.tocsr(),np.array([0]),np.array([0.]),1000.)
    assert np.isfinite(d[0]) and np.isinf(d[1:]).all()
    assert np.allclose(at_points(np.array([100.,200.]),np.array([0,1,-1]),
                       np.array([10.,20.,np.inf]))[:2],[110.,220.])
    assert np.isinf(at_points(np.array([100.,200.]),np.array([-1]),np.array([0.]))[0])
    assert tiles_for_sites([(13.,52.)],15.)
    print("Directed graph, access filtering, snap-offset and unreachable-route tests passed.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top",type=int,default=25)
    p.add_argument("--raw-dir",type=Path,default=Path("data/raw"))
    p.add_argument("--retail-dir",type=Path,default=Path("data/nationwide"))
    p.add_argument("--ranked",type=Path,default=Path("data/robustness/robust_ranked_locations.csv"))
    p.add_argument("--census",type=Path,default=Path("data/census/population.zip"))
    p.add_argument("--out",type=Path,default=Path("data/road_validation"))
    p.add_argument("--gap-km",type=float,default=3.)
    p.add_argument("--catchment-km",type=float,default=2.5)
    p.add_argument("--max-snap-m",type=float,default=250.)
    p.add_argument("--max-route-km",type=float,default=10.)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if not (0<a.top<=1000 and 0<a.gap_km<a.max_route_km and
            a.catchment_km>0 and 0<a.max_snap_m<=1000):
        p.error("Invalid pilot parameters.")
    if a.top>100:
        print("Warning: large local graphs may need substantial RAM.",flush=True)
    sites=pd.read_csv(a.ranked,low_memory=False).sort_values("robust_rank").head(a.top).copy()
    if len(sites)!=a.top or sites[KEY].duplicated().any():
        raise ValueError("Ranking is incomplete or repeats settlement IDs.")
    if sites.robust_rank.tolist()!=list(range(1,a.top+1)):
        raise ValueError("Robust ranks must be consecutive.")
    transform=Transformer.from_crs(4326,3035,always_xy=True)
    sites["easting_m"],sites["northing_m"]=transform.transform(
        sites.longitude.to_numpy(),sites.latitude.to_numpy())
    site_xy=sites[["easting_m","northing_m"]].to_numpy(float)
    pois,report=load_pois(a.retail_dir)
    groceries=pois.loc[pois.category.isin({"supermarket","convenience_grocery"})].copy()
    if groceries.empty:
        raise ValueError("No mapped grocery records.")
    radius=a.catchment_km+a.max_route_km+2*a.max_snap_m/1000+2.
    tiles=tiles_for_sites(sites[["longitude","latitude"]].to_numpy(float),radius)
    print(f"Road pilot: {a.top} candidate anchors, graph windows ~{radius:g} km.",flush=True)
    graph,xy,snap_indices,used=extract_graph(a.raw_dir,source_identity(report),tiles)
    print("Reading nearby 100 m population cells...",flush=True)
    fine,stats=stream_fine(a.census,site_xy,cKDTree(
        groceries[["easting_m","northing_m"]].to_numpy(float)),
        a.catchment_km,0.)
    results,metrics=assess(sites,fine,groceries,graph,xy,snap_indices,
                          a.gap_km,a.catchment_km,a.max_snap_m,a.max_route_km)
    summary={"phase":"5A","method":"Pilot directed motor-vehicle road-network distance, 100 m census cells, nearest permitted mapped road vertex snapping",
             "sites_evaluated":a.top,"source_extracts":used,"graph_vertices":len(xy),
             "graph_directed_edges":int(graph.nnz),"gap_km":a.gap_km,
             "catchment_km":a.catchment_km,"max_snap_m":a.max_snap_m,
             "max_existing_route_km":a.max_route_km,"graph_window_radius_km":radius,
             "census_read":stats,**metrics,
             "limitations":[
                 "Approximate network distances, not travel times or navigation instructions.",
                 "No turn restrictions, node barriers, conditional access or traffic; OSM tags may be missing.",
                 "Nearest-vertex snapping may choose an incorrect or inaccessible road or cross barriers.",
                 "Routes to foreign stores are not included; road graph is truncated to local windows.",
                 "Unsnapped or unresolved routes are unknown; not proof of an access gap.",
                 "Potential resident counts are not demand, users, revenue, or verified installation sites.",
                 "Pilot evaluates existing robust ranking; it does not optimize a road-network portfolio.",
                 "100 m census is from 2022; mapped grocery availability is unverified."
             ]}
    a.out.mkdir(parents=True,exist_ok=True)
    results.to_csv(a.out/"road_validated_locations.csv",index=False,float_format="%.6f")
    (a.out/"road_validation_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    chart(results,a.out/"road_distance_comparison.png")
    print(json.dumps(summary,indent=2))
    print(f"Finished. Outputs: {a.out}")


if __name__=="__main__":
    main()
