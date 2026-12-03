"""Audit public crossing geometry, policy wording and unresolved road-name pairs.

Run with Python from any directory. No labels, predictions or model scores are loaded.
The distances are along the same archived OSM way, not estimates of a walking trip.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "data"
THRESHOLDS = (50, 100, 150)
METRES = Transformer.from_crs(4326, 32650, always_xy=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy_word_counts(path):
    road_words = "路街巷道桥河江"
    expressions = {
        "both_sides": ["两侧", "两边"],
        "shared": ["共享", "共招"],
        "odd_even": ["单号", "双号"],
        "exceptions": ["除外", "不含", "不包括"],
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        texts = [row["text"] for row in csv.DictReader(stream)]
    road_rows = [s for s in texts if any(word in s for word in road_words)]
    return {
        "policy_rows": len(texts), "road_or_water_characters": road_words,
        "rows_with_road_or_water_character": len(road_rows),
        "expressions": expressions,
        "cooccurring_record_counts": {
            role: sum(any(word in s for word in words) for s in road_rows)
            for role, words in expressions.items()
        },
        "unit": "policy record, with overlapping categories and no clause-level interpretation",
    }


def audit_unresolved_road_names(path, ways):
    routes = json.loads(path.read_text(encoding="utf-8"))
    reasons = Counter()
    cases = []
    for item in routes["unresolved"]:
        reason = item["reason"]
        category = "road-chain gap" if reason.startswith("road-chain gap") else reason.partition(":")[0]
        reasons[category] += 1
        if not reason.startswith("missing road: "):
            continue
        missing = reason.removeprefix("missing road: ")
        pair = re.fullmatch(r"(.+[路街巷])[和与](.+[路街巷])", missing)
        if pair is None:
            continue
        parts = [[shapely.LineString(w["xy"]) for w in ways if w.get("name") == name]
                 for name in pair.groups()]
        if all(parts):
            first, second = (shapely.union_all(lines) for lines in parts)
            nearest_m = round(first.distance(second), 1)
        else:
            nearest_m = None
        cases.append({"school": item["school_name"], "district": item["district"], "clause": item["branch"],
                      "query_name": missing, "exact_query_name_ways": sum(w.get("name") == missing for w in ways),
                      "exact_component_ways": dict(zip(pair.groups(), map(len, parts))),
                      "min_distance_between_named_geometries_m": nearest_m})
    return {"accepted_branches": len(routes["accepted"]), "unresolved_branches": len(routes["unresolved"]),
            "unresolved_reason_counts": dict(reasons), "conjoined_missing_road_names": cases}


def ground_level(tags):
    return (
        tags.get("layer", "0") == "0"
        and tags.get("bridge") in (None, "no")
        and tags.get("tunnel") in (None, "no")
    )


def crossing_tracks(features):
    vertices = set()
    accepted = 0
    for feature in features:
        tags = feature["properties"]
        if (tags.get("highway") not in {"footway", "path"}
                or tags.get("footway") != "crossing" or not ground_level(tags)
                or tags.get("foot") not in (None, "yes", "designated", "permissive")
                or tags.get("access") not in (None, "yes", "permissive")
                or tags.get("foot:conditional") or tags.get("access:conditional")):
            continue
        accepted += 1
        vertices.update(map(tuple, feature["geometry"]["coordinates"]))
    return accepted, vertices


def arterial_geometry(features, archived_classes, vertices):
    geoms, measures, attributes = [], [], []
    shared_vertices = set()
    for feature in features:
        tags = feature["properties"]
        wid = str(tags["osm_id"])
        if (tags.get("highway") not in {"primary", "secondary"}
                or not ground_level(tags)
                or archived_classes.get(wid) not in {"major", "secondary"}):
            continue
        lonlat = feature["geometry"]["coordinates"]
        x, y = METRES.transform(*np.asarray(lonlat).T)
        xy = np.column_stack([x, y])
        chainage = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        hits = [i for i, ll in enumerate(lonlat) if tuple(ll) in vertices]
        shared_vertices.update(tuple(lonlat[i]) for i in hits)
        geoms.append(shapely.LineString(xy))
        measures.append(chainage[hits])
        attributes.append((wid, tags.get("name:zh", tags.get("name", ""))))
    return geoms, measures, attributes, shared_vertices


def nearby_pairs(coords, groups):
    # This is the <=650 m, different-group subset of the production 12-NN graph.
    distances, neighbours = cKDTree(coords).query(coords, k=min(13, len(coords)))
    return sorted({
        tuple(sorted((i, int(j))))
        for i, (distances_i, neighbours_i) in enumerate(zip(distances, neighbours))
        for d, j in zip(distances_i, neighbours_i)
        if 0 < d <= 650 and groups[i] != groups[j]
    })


def audit_district(pack_path, sites_by_id, roads, tree, measures, attributes):
    with gzip.open(pack_path, "rb") as f:
        pack = pickle.load(f)["u_hard_g1"]
    ids = pack["site_ids"]
    coords = np.asarray(pack["coords"])
    known = [bool(row["rule_known"] and row["rule_school_ids"]) for row in pack["rule_records"]]
    pairs = nearby_pairs(coords, pack["groups"])
    lines = [shapely.LineString([coords[i], coords[j]]) for i, j in pairs]
    li, ri = tree.query(lines, predicate="crosses")
    per_edge = {}
    for edge, road in zip(li.tolist(), ri.tolist()):
        inter = lines[edge].intersection(roads[road])
        points = [p for p in shapely.get_parts(inter) if p.geom_type == "Point"]
        for p in points:
            m = float(roads[road].project(p))
            distance = float(np.min(abs(measures[road] - m))) if len(measures[road]) else None
            per_edge.setdefault(edge, []).append((road, distance))
    coverage = {}
    for t in THRESHOLDS:
        matched = {e for e, items in per_edge.items() if any(d is not None and d <= t for _, d in items)}
        endpoints = {i for e in matched for i in pairs[e]}
        coverage[str(t)] = {
            "pairs_near_at_least_one_contact": len(matched),
            "pairs_near_contact_on_every_intersected_arterial_piece": sum(
                all(d is not None and d <= t for _, d in per_edge[e]) for e in matched),
            "public_sites_touched": len(endpoints),
            "original_rule_unknown_public_sites_touched": sum(not known[i] for i in endpoints),
        }
    examples = []
    for edge, items in per_edge.items():
        i, j = pairs[edge]
        eligible = [(d, rid) for rid, d in items if d is not None and attributes[rid][1]]
        if not eligible or (known[i] and known[j]):
            continue
        d, rid = min(eligible)
        if d > 50 or lines[edge].length > 350:
            continue
        wid, name = attributes[rid]
        examples.append({
            "road": name, "osm_way_id": wid, "sites": [sites_by_id[ids[k]] for k in (i, j)],
            "site_ids": [ids[i], ids[j]], "old_rule_known": [known[i], known[j]],
            "pair_straight_m": round(lines[edge].length, 1),
            "distance_along_same_way_to_contact_m": round(d, 1),
        })
    examples.sort(key=lambda row: (abs(row["distance_along_same_way_to_contact_m"] - 25), row["site_ids"]))
    return {
        "public_sites": len(ids), "original_rule_unknown_public_sites": sum(not k for k in known),
        "different_group_12nn_pairs_max_650m": len(pairs),
        "pairs_crossing_an_archived_surface_primary_or_secondary_way": len(per_edge),
        "thresholds_m": coverage, "illustrations": examples[:2],
    }


def main():
    raw = DATA / "shenzhen" / "raw" / "map" / "roads_osm.json"
    features = json.loads(raw.read_text(encoding="utf-8"))["features"]
    assert all(f["geometry"]["type"] == "LineString" for f in features)
    slim, hashes, types_by_city = {}, {}, {}
    route_file = ROOT / "outputs" / "road_chain_20261201" / "public_geometry" / "boundary_routes.json"
    hashes[route_file.relative_to(ROOT).as_posix()] = digest(route_file)
    for city in ("shenzhen", "changsha", "hangzhou"):
        path = DATA / city / "raw" / "map" / "osm_lines.pkl"
        ways = pickle.loads(path.read_bytes())
        types_by_city[city] = {"ways": len(ways), "fields": sorted({k for w in ways for k in w})}
        if city == "shenzhen":
            slim = {str(w["wid"]): w["cls"] for w in ways}
        if city == "hangzhou":
            name_audit = audit_unresolved_road_names(route_file, ways)
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    hashes[raw.relative_to(ROOT).as_posix()] = digest(raw)
    accepted, vertices = crossing_tracks(features)
    roads, measures, attrs, contacts = arterial_geometry(features, slim, vertices)
    tree = shapely.STRtree(roads)
    catalog = DATA / "tabular_catalog" / "sites.csv"
    with catalog.open(encoding="utf-8-sig", newline="") as stream:
        sites = {(r["district"], r["site_id"]): r["name"] for r in csv.DictReader(stream) if r["city"] == "深圳"}
    hashes[catalog.relative_to(ROOT).as_posix()] = digest(catalog)
    policy = DATA / "tabular_catalog" / "policy.csv"
    hashes[policy.relative_to(ROOT).as_posix()] = digest(policy)
    districts = {}
    for path in sorted((DATA / "shenzhen" / "compiled_v13").glob("*_pack.pkl.gz")):
        name = path.name.split("_")[0]
        district_ids = {key: val for (district, key), val in sites.items() if name == district}
        districts[name] = audit_district(path, district_ids, roads, tree, measures, attrs)
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    assert len(districts) == 4
    totals = {key: sum(v[key] for v in districts.values()) for key in (
        "public_sites", "original_rule_unknown_public_sites", "different_group_12nn_pairs_max_650m",
        "pairs_crossing_an_archived_surface_primary_or_secondary_way")}
    totals["thresholds_m"] = {str(t): dict(sum((
        Counter(v["thresholds_m"][str(t)]) for v in districts.values()), Counter())) for t in THRESHOLDS}
    archive = [f["properties"] for f in features]
    result = {
        "scope": "public Shenzhen crossing geometry, three-city public policy wording, and Hangzhou public road-chain parser records; no predictions, outcomes, target supervision or new OSM downloads",
        "definition": "Exact shared WGS84 coordinate (no OSM node IDs in this file), on a permitted footway/path tagged footway=crossing and archived primary/secondary road; both with no known bridge, tunnel or nonzero layer. Distance measured along the intersected OSM way from the straight site-pair crossing. A near-contact does not prove an end-to-end walking path. Missing contacts are unknown.",
        "counts_are": "features, distinct coordinates, graph pairs and sites respectively; never counts of confirmed crossing facilities or scored cases",
        "slim_archives": types_by_city,
        "raw_shenzhen": {"line_features": len(features), "with_crossing_key": sum("crossing" in p for p in archive),
                        "unique_way_ids": len({p["osm_id"] for p in archive}),
                        "with_alt_name_key": sum("alt_name" in p for p in archive),
                        "with_old_name_key": sum("old_name" in p for p in archive),
                        "footway_crossing": sum(p.get("footway") == "crossing" for p in archive),
                        "footway_sidewalk": sum(p.get("footway") == "sidewalk" for p in archive),
                        "line_features_with_entrance_tag": sum("entrance" in p for p in archive),
                        "filtered_crossing_ways": accepted, "filtered_arterial_ways": len(roads),
                        "arterial_ways_with_shared_coordinate": sum(bool(len(a)) for a in measures),
                        "unique_shared_coordinates": len(contacts)},
        "totals": totals, "districts": districts, "policy_text_screen": policy_word_counts(policy),
        "hangzhou_public_road_names": name_audit,
        "input_sha256": hashes,
    }
    target = OUT / "public_crossings.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"raw": result["raw_shenzhen"], "totals": totals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
