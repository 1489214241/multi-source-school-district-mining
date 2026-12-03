"""Compile ordered policy road chains into local boundary walks.

An ordered staircase boundary cannot be represented by intersecting all of its
unbounded directional half-planes. We connect successive named roads and keep
the intervening line substrings, retaining the actual bends of each road.
"""
from __future__ import annotations
import re
import numpy as np
import shapely
from shapely.geometry import LineString,Point,Polygon
from shapely.ops import linemerge,nearest_points,substring
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

PAT=re.compile(r"([\u4e00-\u9fff]{2,24}?)(延伸段)?以([东西南北])")
INWARD={"东":np.array([1.,0.]),"西":np.array([-1.,0.]),"南":np.array([0.,-1.]),"北":np.array([0.,1.])}


def _parts(g):
    if g.geom_type in ("Point","LineString"):
        return [g]
    return [p for x in shapely.get_parts(g) for p in _parts(x)]


def named_line(name,extended,ways,campus):
    exact=[w for w in ways if w.get("name")==name and len(w["xy"])>=2]
    candidates=exact
    if not exact:
        candidates=[w for w in ways if str(w.get("name") or "").endswith(name) and len(w["xy"])>=2]
    if not candidates:
        raise ValueError(f"missing road: {name}")
    by_name={}
    for w in candidates:
        by_name.setdefault(w["name"],[]).append(LineString(w["xy"]))
    selected_name=min(by_name,key=lambda nm:min(g.distance(campus) for g in by_name[nm]))
    gs=by_name[selected_name]
    local=[g for g in gs if g.distance(campus)<12000]
    if not local:
        raise ValueError(f"road too far: {name}")
    union=shapely.unary_union(local)
    lines=[g for g in _parts(union) if g.geom_type=="LineString" and g.length>1]
    if not lines:
        raise ValueError(f"no usable geometry: {name}")
    if extended:
        merged=union if union.geom_type=="LineString" else linemerge(union)
        long=[g for g in _parts(merged) if g.geom_type=="LineString"]
        nearest=min(g.distance(campus) for g in long)
        line=max((g for g in long if g.distance(campus)<=nearest+100),key=lambda g:g.length)
        xy=np.asarray(line.coords)
        left=xy[0]-xy[min(3,len(xy)-1)]; right=xy[-1]-xy[max(0,len(xy)-4)]
        left/=max(np.linalg.norm(left),1e-9); right/=max(np.linalg.norm(right),1e-9)
        union=shapely.unary_union([union,LineString(np.vstack([xy[0]+3000*left,xy,xy[-1]+3000*right]))])
    return union,{"requested":name,"resolved":selected_name,"extension_m":3000 if extended else 0,"length_m":union.length,"campus_distance_m":union.distance(campus)}


def road_subpath(geometry,start,end):
    """Shortest walk on all fragments of one named road, with small map gaps."""
    segments=[]
    for line in _parts(geometry):
        if line.geom_type=="LineString":
            xy=np.asarray(line.coords)
            segments.extend(np.stack([xy[:-1],xy[1:]],axis=1))
    segments=np.asarray(segments)
    geoms=shapely.linestrings(segments)
    tree=shapely.STRtree(geoms)
    points,inv=np.unique(np.round(segments.reshape(-1,2),4),axis=0,return_inverse=True)
    edges={}
    def edge(i,j,c):
        if i!=j:
            edges[i,j]=min(edges.get((i,j),float("inf")),c)
            edges[j,i]=min(edges.get((j,i),float("inf")),c)
    for (i,j),xy in zip(inv.reshape(-1,2),segments):
        edge(int(i),int(j),float(np.linalg.norm(xy[0]-xy[1])))
    # Same-name fragments can be disconnected at junctions or carriageways.
    # Bridging stays local; the actual artificial gaps are recorded per route.
    for i,j in cKDTree(points).query_pairs(80.):
        edge(i,j,float(np.linalg.norm(points[i]-points[j])))
    pcoords=points.tolist()
    endpoints=[]
    for pt in (start,end):
        si=int(tree.nearest(pt)); line=geoms[si]
        foot=line.interpolate(line.project(pt)); pi=len(pcoords)
        pcoords.append(list(foot.coords[0])); endpoints.append(pi)
        for vertex in inv.reshape(-1,2)[si]:
            edge(pi,int(vertex),float(foot.distance(Point(points[vertex]))))
    rr,cc=zip(*edges); costs=list(edges.values())
    graph=csr_matrix((costs,(rr,cc)),shape=(len(pcoords),len(pcoords)))
    dist,prev=dijkstra(graph,directed=False,indices=endpoints[0],return_predecessors=True)
    if not np.isfinite(dist[endpoints[1]]):
        raise ValueError("named road has disconnected fragments along required section")
    path=[endpoints[1]]
    while path[-1]!=endpoints[0]:
        path.append(int(prev[path[-1]]))
    return LineString([pcoords[i] for i in reversed(path)])


def compile_chain(text,ways,campus_xy):
    tokens=PAT.findall(text)
    if len(tokens)<4:
        raise ValueError("fewer than four directional road clauses")
    campus=Point(campus_xy)
    lines,meta=[],[]
    for name,ext,direction in tokens:
        line,info=named_line(name,bool(ext),ways,campus)
        lines.append(line); meta.append({**info,"direction":direction})
    joints=[]; gaps=[]
    for i,a in enumerate(lines):
        b=lines[(i+1)%len(lines)]
        inter=a.intersection(b)
        pts=[]
        if not inter.is_empty:
            for x in _parts(inter):
                pts.append(x if x.geom_type=="Point" else x.interpolate(.5,normalized=True))
        if pts:
            joint=min(pts,key=lambda p:p.distance(campus)); gap=0.
        else:
            pa,pb=nearest_points(a,b); gap=pa.distance(pb)
            if gap>250:
                raise ValueError(f"road-chain gap {gap:.1f}m: {tokens[i][0]} / {tokens[(i+1)%len(lines)][0]}")
            joint=Point((np.asarray(pa.coords[0])+np.asarray(pb.coords[0]))/2)
        joints.append(joint); gaps.append(gap)
    boundary=[]; midpoints=[]
    for i,line in enumerate(lines):
        start,end=joints[i-1],joints[i]
        section=road_subpath(line,start,end)
        if section.geom_type!="LineString" or section.length<1:
            raise ValueError("degenerate boundary section")
        boundary.extend([start.coords[0],*section.coords,end.coords[0]])
        midpoints.append(section.interpolate(.5,normalized=True))
    polygon=Polygon(boundary)
    repair=None
    if not polygon.is_valid:
        repaired=shapely.make_valid(polygon)
        polys=[p for p in shapely.get_parts(repaired) if p.geom_type=="Polygon"]
        if not polys:
            raise ValueError("self-intersecting boundary without polygon interior")
        largest=max(polys,key=lambda p:p.area)
        total=sum(p.area for p in polys)
        if largest.area < .98*total or abs(largest.area-polygon.area)>max(.02*largest.area,1000.):
            raise ValueError("self-intersection changes more than 2 percent of boundary area")
        repair={"original_area":polygon.area,"repaired_area":largest.area,"other_piece_area":total-largest.area}
        polygon=largest
    if not 20000<polygon.area<40e6:
        raise ValueError(f"implausible enclosed area {polygon.area/1e6:.3f}km2")
    side_checks=[]
    for point,(_,_,direction) in zip(midpoints,tokens):
        side_checks.append(bool(polygon.covers(Point(np.asarray(point.coords[0])+20*INWARD[direction]))))
    if np.mean(side_checks)<.75:
        raise ValueError("direction clauses disagree with reconstructed polygon interior")
    return polygon,{"clauses":meta,"joints":[list(p.coords[0]) for p in joints],"gaps_m":gaps,
                    "area_km2":polygon.area/1e6,"direction_consistency":float(np.mean(side_checks)),
                    "campus_inside":bool(polygon.buffer(100).covers(campus)),"policy_text":text,"repair":repair,
                    "boundary_xy":[list(x) for x in polygon.exterior.coords]}
