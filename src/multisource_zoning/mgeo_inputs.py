"""Public text, city-local OSM context and geographic pair features for MGeo."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import json
import pickle

import numpy as np
from pyproj import Transformer
from scipy.spatial.distance import cdist
import shapely
from shapely.geometry import shape

from .audit_guard import REPO_ROOT


MAP_TOKENS = 7  # one CLS, then up to six public map objects
NEAR_METRES = 300
FEATURES = ("same_district", "log_distance_km", "proximity_km", "inverse_rank",
            "east", "north", "cross_major", "cross_rail_or_river", "crossing_measured")


def rows(name):
    with (REPO_ROOT / "data/tabular_catalog" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def unique_text(values):
    return list(dict.fromkeys(str(v).strip() for v in values if isinstance(v, str) and v.strip()))


class PublicMap:
    def __init__(self, city, epsg):
        mapdir = REPO_ROOT / "data" / city / "raw/map"
        with (mapdir / "osm_lines.pkl").open("rb") as handle:
            records = pickle.load(handle)
        road_classes = {"major", "secondary", "tertiary", "local"}
        roads = [r for r in records if r["cls"] in road_classes and len(r["xy"]) >= 2]
        self.names = [r.get("name", "") for r in roads]
        self.lines = np.asarray([shapely.LineString(r["xy"]) for r in roads], dtype=object)
        self.road = shapely.STRtree(self.lines)
        self.barriers = [shapely.STRtree([shapely.LineString(r["xy"]) for r in records
                                          if r["cls"] in kinds and len(r["xy"]) >= 2])
                         for kinds in ({"major"}, {"rail", "river"})]
        self.to_geo = Transformer.from_crs(epsg, 4326, always_xy=True)
        wgs_lines = shapely.transform(self.lines, self.to_geo.transform, interleaved=False)
        self.road_boxes = shapely.bounds(wgs_lines)
        self.city_box = shapely.total_bounds(wgs_lines)
        self.areas = []
        self.area_names = []
        public_areas = mapdir / "admin_boundaries.json.gz"
        if public_areas.exists():
            with gzip.open(public_areas, "rt", encoding="utf-8-sig") as raw:
                doc = json.load(raw)
            if doc.get("catchment_polygons") is not False or doc["crs_name"].upper() != "EPSG:4326":
                raise ValueError("Expected public WGS84 administrative boundaries")
            city_extent = shapely.box(*self.city_box)
            for f in doc["features"]:
                geom = shape(f["geometry"])
                if f["properties"].get("admin_level") == "8" and geom.intersects(city_extent):
                    self.areas.append(geom)
                    self.area_names.append(f["properties"].get("name", ""))
        self.area_tree = shapely.STRtree(self.areas)
        if self.areas:
            mins = np.minimum(self.city_box[:2], shapely.total_bounds(self.areas)[:2])
            maxs = np.maximum(self.city_box[2:], shapely.total_bounds(self.areas)[2:])
            self.city_box = np.r_[mins, maxs]
        self.low = np.trunc(self.city_box[:2] * 10000)
        self.scale = ((self.city_box[2:] - self.city_box[:2]) * 10000 + 1) / 2000

    def token(self, bbox, loc, kind):
        low, high = np.asarray(bbox[:2]), np.asarray(bbox[2:])
        extent = np.where(high == low, 0.0001, high - low)
        abs_ids = np.ceil((np.trunc(np.asarray(bbox).reshape(2, 2) * 10000) - self.low) / self.scale)
        rel = (loc - np.stack([low, low + extent])) / extent
        rel_ids = np.sign(rel) * np.minimum(20, np.trunc(abs(rel) * 10)) + 23
        return [2, kind, 3 if kind == 3 else 4, *np.clip(abs_ids.flatten() + 3, 3, 2003),
                *rel_ids.flatten()]

    def contexts(self, xy):
        metric_points = shapely.points(xy)
        lon, lat = self.to_geo.transform(xy[:, 0], xy[:, 1])
        locations = np.column_stack((lon, lat))
        geo_points = shapely.points(locations)
        near_q, near_r = self.road.query(metric_points, predicate="dwithin", distance=NEAR_METRES)
        ranges = shapely.distance(metric_points[near_q], self.lines[near_r])
        near = defaultdict(list)
        for ix in np.lexsort((near_r, ranges, near_q)):
            near[int(near_q[ix])].append(int(near_r[ix]))
        contained = defaultdict(list)
        for qi, ai in self.area_tree.query(geo_points, predicate="intersects").T:
            contained[int(qi)].append(int(ai))
        tokens = np.zeros((len(xy), MAP_TOKENS, 11), dtype=np.int64)
        tokens[:, 0, 0] = 1
        texts = []
        stats = defaultdict(int)
        for qi, loc in enumerate(locations):
            areas = sorted(contained[qi], key=lambda ai: (self.areas[ai].area, ai))[:2]
            roads = near[qi]
            geo = [self.token(self.areas[ai].bounds, loc, 3) for ai in areas]
            geo.extend(self.token(self.road_boxes[ri], loc, 4) for ri in roads[:MAP_TOKENS - 1 - len(geo)])
            if geo:
                tokens[qi, 1:1 + len(geo)] = geo
            named = next((ri for ri in roads if self.names[ri]), None)
            words = [self.area_names[ai] for ai in areas]
            if named is not None:
                nearest = shapely.shortest_line(metric_points[qi], self.lines[named]).coords[-1]
                dx, dy = np.asarray(nearest) - xy[qi]
                direction = ("东", "东北", "北", "西北", "西", "西南", "南", "东南")[
                    int(np.floor(np.arctan2(dy, dx) / (np.pi / 4) + 0.5)) % 8]
                words.append(f"{direction}侧{self.names[named]}")
            texts.append(" ".join(unique_text(words)))
            stats["locations"] += 1
            stats["with_road"] += int(bool(roads))
            stats["with_named_road"] += int(named is not None)
            stats["with_area"] += int(bool(areas))
            stats["masked_object_tokens"] += len(geo)
        return tokens, texts, dict(stats)

    def pair_features(self, xy, school_xy, admin, school_admin):
        distances = cdist(xy, school_xy)
        rank = np.argsort(np.argsort(distances, axis=1, kind="stable"), axis=1, kind="stable")
        delta = (school_xy[None, :, :] - xy[:, None, :]) / np.maximum(distances[:, :, None], 1)
        nearby = distances <= 4500
        q, s = np.nonzero(nearby)
        crosses = np.zeros((*distances.shape, len(self.barriers)), dtype=np.float32)
        for start in range(0, len(q), 2048):
            qs, ss = q[start:start + 2048], s[start:start + 2048]
            lines = shapely.linestrings(np.stack([xy[qs], school_xy[ss]], axis=1))
            for i, tree in enumerate(self.barriers):
                hits, _ = tree.query(lines, predicate="intersects")
                crosses[qs, ss, i] = np.log1p(np.bincount(hits, minlength=len(qs)))
        return np.stack([np.equal.outer(admin, school_admin), np.log1p(distances / 1000),
                         np.exp(-distances / 1000), 1 / (rank + 1), delta[..., 0], delta[..., 1],
                         crosses[..., 0], crosses[..., 1], nearby], axis=-1).astype(np.float32), rank


@dataclass
class DistrictInputs:
    site_ids: list
    school_ids: list
    q_tokens: list
    s_tokens: list
    policy_tokens: list
    q_gis: np.ndarray
    s_gis: np.ndarray
    spatial: np.ndarray
    ranks: np.ndarray
    stats: dict


def load_city_inputs(city, packs, tokenizer):
    sites = {(r["district"], r["site_id"]): r for r in rows("sites")}
    schools = {r["school_id"]: r for r in rows("schools")}
    policies = defaultdict(list)
    for r in rows("policy"):
        policies[r["school_id"]].append(r["text"])
    epsgs = {int(sites[d, sid]["epsg"]) for d, pk in packs.items() for sid in pk["site_ids"]}
    epsgs.update(int(schools[s]["epsg"]) for pk in packs.values() for s in pk["school_ids"])
    if len(epsgs) != 1:
        raise ValueError(f"Inconsistent projected coordinate systems for {city}: {epsgs}")
    map_data = PublicMap(city, epsgs.pop())
    root = REPO_ROOT / "data" / city / "raw"
    school_addresses = {}
    for d in packs:
        for raw in json.loads((root / d / "schools.json").read_bytes()):
            school_addresses[raw["school_id"]] = unique_text([raw.get("address"), raw.get("school_address")])
    result = {}
    school_cache = {}
    for d, pack in packs.items():
        site_ids, school_ids = list(pack["site_ids"]), list(pack["school_ids"])
        qrows = [sites[d, q] for q in site_ids]
        srows = [schools[s] for s in school_ids]
        xy = np.asarray([(r["x"], r["y"]) for r in qrows], dtype=float)
        sxy = np.asarray([(r["x"], r["y"]) for r in srows], dtype=float)
        query_gis, q_places, q_stats = map_data.contexts(xy)
        sk = tuple(school_ids)
        if sk not in school_cache:
            sg, s_places, s_stats = map_data.contexts(sxy)
            names = [" ".join(unique_text([s["name"], s["district"], *school_addresses[s["school_id"]], place]))
                     for s, place in zip(srows, s_places)]
            ptexts = ["。".join(unique_text(policies[s])) for s in school_ids]
            if not all(ptexts):
                raise ValueError(f"Missing policy text in {d}")
            school_cache[sk] = (sg, s_stats, tokenizer(names, add_special_tokens=False)["input_ids"],
                                tokenizer(ptexts, add_special_tokens=False)["input_ids"])
        school_gis, s_stats, name_ids, clause_ids = school_cache[sk]
        raw_sites = {z["site_id"]: z for z in json.loads((root / d / "sites.json").read_bytes())}
        blds = json.loads((root / d / "buildings.json").read_bytes())
        by_id = {z["building_id"]: z for z in blds}
        by_row = {int(z["row_index"]): z for z in blds} if city == "changsha" else {}
        qtexts = []
        for r, place in zip(qrows, q_places):
            z = raw_sites[r["site_id"]]
            members = z.get("coordinate_group_building_ids") or z.get("building_ids") or [z.get("building_id")]
            linked = [by_id[m] for m in members if m in by_id]
            if not linked and city == "changsha":
                b = by_row.get(int(z["row_index"]), {})
                if b.get("building_name") == r["name"]:
                    linked = [b]
            words = [r["name"], r["administrative_district"], place, z.get("address")]
            words.extend(z.get("coordinate_group_building_names") or z.get("building_names") or [])
            for b in linked:
                words.extend([b.get("building_name"), b.get("address"), b.get("source_block"), b.get("source_business_area")])
                words.extend(b.get("building_name_aliases") or [])
                words.extend(x.get("name") if isinstance(x, dict) else x for x in b.get("aliases") or [])
                public = b.get("raw_record") or {}
                words.extend([public.get("address"), public.get("地址"), public.get("小区地址")])
            qtexts.append(" ".join(unique_text(words)))
        qtokens = tokenizer(qtexts, add_special_tokens=False)["input_ids"]
        spatial, ranks = map_data.pair_features(xy, sxy, [r["administrative_district"] for r in qrows],
                                                [s["district"] for s in srows])
        result[d] = DistrictInputs(site_ids, school_ids, qtokens, name_ids, clause_ids, query_gis, school_gis,
                                   spatial, ranks, {"query": q_stats, "school": s_stats})
    return result
