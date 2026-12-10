#!/usr/bin/env python3
"""
hm_route_poc.py - Trial mapping mountain-trail verification: standalone geospatial pipeline.

Question answered per ticket:
    "Does the red candidate route correspond to a genuine, physically existing
     path in the underlying mountain / forest terrain?"

Stages (see project brief):
    1  GeoJSON inspection        - find red/yellow features, validate CRS, summarise geometry
    2  Reference map data        - mapped highway/route lines around the red route (OSM, or a local file)
    3  Geospatial matching       - distance / direction / continuity of red vs reference lines
    4  Terrain verification      - georeference the clean screenshot, test for a linear
                                   feature beneath the route against matched control lines
    5  Decision engine          - Accept / Reject / Manual review (a recommendation only)

Design rules taken from the brief:
    * The red route is checked against every mapped line in the reference data within the AOI,
      including roads, tracks, paths, and other highway types.
    * The yellow route is informational only and is not the reference dataset.
    * A missing mapped line is NOT evidence that no path exists.
    * Pixel comparison is not the decision basis; imagery is checked against geometry.
    * Anything uncertain goes to Manual review.

All thresholds live in Config and are PLACEHOLDERS until calibrated on expert-reviewed
tickets (brief section 7). Override with --config thresholds.json.
"""
from __future__ import annotations

import argparse
import colorsys
import csv
import datetime as dt
import hashlib
import json
import logging
import math
import re
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib
import numpy as np
import pyproj
import shapely
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.ops import linemerge

from .satellite_imagery import SatelliteImageryError, retrieve_satellite_imagery

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("hm_poc")

DECISION_ACCEPT = "Accept"
DECISION_REJECT = "Reject"
DECISION_MANUAL = "Manual review"


# =============================================================================
# Configuration (placeholders - calibrate against expert decisions)
# =============================================================================
@dataclass
class Config:
    # Stage 2
    aoi_buffer_m: float | None = None
    osm_highway_tags: tuple | None = None
    osm_timeout_s: int = 180
    # Stage 3
    sample_step_m: float = 3.0
    tol_tight_m: float = 10.0          # "same trail" allowing for map / digitising offset
    tol_loose_m: float = 25.0          # "a trail is nearby"
    max_bearing_diff_deg: float = 35.0  # red must run roughly parallel to the trail it matches
    min_run_m: float = 15.0            # shorter gaps are closed, shorter matched runs ignored
    map_strong_coverage: float = 0.80
    map_strong_longest_run: float = 0.60
    far_from_map_m: float = 50.0       # red never comes closer than this to any reference line
    # Stage 4
    max_align_residual_px: float = 3.0
    max_ground_m_per_px: float = 2.5   # coarser than this a footpath is sub-pixel
    lateral_tol_m: float = 2.0
    control_offsets_m: tuple = (10.0, 14.0, 18.0, 22.0)  # control lines, both sides of the route
    terrain_gap_close_m: float = 10.0
    terrain_strong_score: float = 0.60
    terrain_strong_run: float = 0.50
    terrain_weak_score: float = 0.15
    canopy_green_fraction: float = 0.85
    canopy_dark_gray: float = 100.0
    # Stage 5
    allow_terrain_only_accept: bool = False
    min_route_length_m: float = 20.0


def load_config(path: str | None) -> Config:
    cfg = Config()
    if path:
        data = json.loads(Path(path).read_text())
        valid = {f.name for f in fields(Config)}
        for key, value in data.items():
            if key not in valid:
                raise SystemExit(f"Unknown config key '{key}'. Valid keys: {sorted(valid)}")
            if key == "osm_highway_tags" and value is not None:
                value = tuple(value)
            elif isinstance(getattr(cfg, key), tuple):
                value = tuple(value)
            setattr(cfg, key, value)
    return cfg


# =============================================================================
# Generic helpers
# =============================================================================
def bool_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of consecutive True values."""
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill interior False gaps of at most max_gap samples."""
    out = mask.copy()
    for i0, i1 in bool_runs(~mask):
        if i0 > 0 and i1 < len(mask) - 1 and (i1 - i0 + 1) <= max_gap:
            out[i0:i1 + 1] = True
    return out


def bearing_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Undirected angle between two bearings in degrees, 0..90."""
    return np.abs((a - b + 90.0) % 180.0 - 90.0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def clean_nan(obj):
    """Replace NaN/inf floats with None so the JSON is strictly valid."""
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_nan(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    return obj


def parse_coordinates(value: str) -> list[list[float]]:
    """Parse semicolon-separated longitude,latitude coordinate pairs."""
    coordinates = []
    for pair in value.split(";"):
        parts = pair.strip().split(",")
        if len(parts) != 2:
            raise ValueError(f"Expected longitude,latitude pair, got {pair.strip()!r}.")
        try:
            lon, lat = (float(part.strip()) for part in parts)
        except ValueError as exc:
            raise ValueError(f"Coordinates must be numbers, got {pair.strip()!r}.") from exc
        if not math.isfinite(lon) or not math.isfinite(lat):
            raise ValueError("Coordinates must be finite numbers.")
        if not -180 <= lon <= 180 or not -90 <= lat <= 90:
            raise ValueError(f"Coordinate out of range: longitude {lon}, latitude {lat}.")
        coordinates.append([lon, lat])
    if len(coordinates) < 2:
        raise ValueError("Enter at least two longitude,latitude coordinate pairs.")
    if len({tuple(point) for point in coordinates}) < 2:
        raise ValueError("Coordinates must contain at least two distinct points.")
    return coordinates


def write_coordinate_geojson(coordinates: list[list[float]], path: Path) -> None:
    """Save user-supplied route coordinates as a candidate-route GeoJSON."""
    feature = {
        "type": "Feature",
        "properties": {
            "name": "User-provided route",
            "role": "candidate",
            "stroke": "#ff0000",
            "source": "user-provided coordinates",
        },
        "geometry": {"type": "LineString", "coordinates": coordinates},
    }
    collection = {"type": "FeatureCollection", "features": [feature]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, indent=2), encoding="utf-8")


# =============================================================================
# Stage 1 - GeoJSON inspection
# =============================================================================
RED_RE = re.compile(r"\b(red|candidate|unidentified|unverified|unknown)\b")
YELLOW_RE = re.compile(r"\b(yellow|main|reference|primary)\b")
COLOUR_KEYS = ("stroke", "color", "colour", "line-color", "line_color", "route_color")


def _hue_sat(value: str):
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", value.strip())
    if not m:
        return None
    r, g, b = (int(m.group(1)[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, s, _ = colorsys.rgb_to_hsv(r, g, b)
    return h * 360, s


def role_of(row) -> str | None:
    """'red' / 'yellow' from property text or stroke colour; None if absent or ambiguous."""
    red = yellow = False
    for key, val in row.items():
        if key == "geometry" or not isinstance(val, str):
            continue
        if key.lower() in COLOUR_KEYS:
            hs = _hue_sat(val)
            if hs:
                h, s = hs
                red |= s > 0.5 and (h < 20 or h > 340)
                yellow |= s > 0.5 and 40 <= h <= 70
                continue
        low = val.lower()
        red |= bool(RED_RE.search(low))
        yellow |= bool(YELLOW_RE.search(low))
    if red == yellow:
        return None
    return "red" if red else "yellow"


def _merge_lines(geoms):
    lines = []
    for g in geoms:
        lines.extend(g.geoms if g.geom_type == "MultiLineString" else [g])
    return linemerge(lines) if len(lines) > 1 else lines[0]


def load_routes(path: Path):
    gdf = gpd.read_file(path)
    insp = {"file": str(path), "n_features": int(len(gdf)),
            "crs_declared": str(gdf.crs) if gdf.crs else None, "warnings": [], "features": []}
    if gdf.crs is None:
        if len(gdf) and np.abs(gdf.total_bounds).max() <= 180:
            gdf = gdf.set_crs(4326)
            insp["warnings"].append("No CRS declared; assumed EPSG:4326 (GeoJSON default).")
        else:
            raise SystemExit("GeoJSON has no CRS and coordinates are outside lon/lat range.")
    gdf = gdf.to_crs(4326)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = shapely.force_2d(gdf.geometry.values)
    b = gdf.total_bounds
    if b[0] < -180 or b[2] > 180 or b[1] < -90 or b[3] > 90:
        raise SystemExit(f"Coordinates outside lon/lat range {b.tolist()} - axis order swapped or projected CRS?")
    lines = gdf[gdf.geom_type.isin(["LineString", "MultiLineString"])].copy()
    if lines.empty:
        raise SystemExit("GeoJSON contains no LineString features.")
    lines["role"] = [role_of(r) for _, r in lines.iterrows()]

    if not (lines.role == "red").any():
        if len(lines) == 2:
            order = lines.geometry.length.sort_values().index
            lines.loc[order[0], "role"] = "red"
            lines.loc[order[1], "role"] = "yellow"
            insp["warnings"].append("Roles not found in properties; used length heuristic "
                                    "(shorter = red candidate, longer = yellow reference).")
            insp["role_inference"] = "length_heuristic"
        else:
            props = [{k: v for k, v in r.items() if k != "geometry"} for _, r in lines.iterrows()]
            raise SystemExit("Could not identify the red feature. Feature properties found:\n"
                             + json.dumps(props, indent=2, default=str)
                             + "\nName/colour the red feature (e.g. role='candidate' or stroke='#ff0000').")
    else:
        insp["role_inference"] = "properties"

    red = _merge_lines(list(lines[lines.role == "red"].geometry))
    yel_rows = lines[lines.role == "yellow"]
    yellow = _merge_lines(list(yel_rows.geometry)) if len(yel_rows) else None
    if yellow is None:
        insp["warnings"].append("No yellow reference feature found (not required for the decision).")
    for _, r in lines.iterrows():
        insp["features"].append({"role": r.role, "geometry": r.geometry.geom_type,
                                 "properties": {k: v for k, v in r.items() if k not in ("geometry", "role")}})
    return red, yellow, insp


def summarise_route(g4326, g_m) -> dict:
    parts = list(g_m.geoms) if g_m.geom_type == "MultiLineString" else [g_m]
    parts4 = list(g4326.geoms) if g4326.geom_type == "MultiLineString" else [g4326]
    gaps = [float(parts[i].distance(parts[i + 1])) for i in range(len(parts) - 1)]
    nverts = sum(len(p.coords) for p in parts)
    start, end = parts4[0].coords[0], parts4[-1].coords[-1]
    return {"length_m": float(g_m.length), "n_parts": len(parts), "n_vertices": int(nverts),
            "n_segments": int(nverts - len(parts)), "gap_between_parts_m": gaps,
            "start_lonlat": [start[0], start[1]], "end_lonlat": [end[0], end[1]],
            "bounds_lonlat": [float(v) for v in g4326.bounds]}


# =============================================================================
# Sampling
# =============================================================================
@dataclass
class Samples:
    xy: np.ndarray       # (n, 2) metric coordinates
    bearing: np.ndarray  # degrees clockwise from north
    along: np.ndarray    # metres along the route
    part: np.ndarray     # part index


def sample_route(geom, step: float) -> Samples:
    parts = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
    xs, br, al, pt = [], [], [], []
    offset = 0.0
    for i, p in enumerate(parts):
        length = p.length
        if length < 1e-6:
            continue
        n = max(2, int(math.ceil(length / step)) + 1)
        d = np.linspace(0, length, n)
        pts = shapely.get_coordinates(shapely.line_interpolate_point(p, d))
        a = shapely.get_coordinates(shapely.line_interpolate_point(p, np.clip(d - 1.5, 0, length)))
        b = shapely.get_coordinates(shapely.line_interpolate_point(p, np.clip(d + 1.5, 0, length)))
        bearing = np.degrees(np.arctan2(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])) % 360
        xs.append(pts)
        br.append(bearing)
        al.append(d + offset)
        pt.append(np.full(n, i))
        offset += length
    return Samples(np.vstack(xs), np.concatenate(br), np.concatenate(al), np.concatenate(pt))


# =============================================================================
# Stage 2 - reference map data
# =============================================================================
def get_reference(mode: str, aoi4326, cfg: Config, cache_dir: Path, ref_file: str | None):
    """Return (GeoDataFrame in EPSG:4326 with ref_id/highway/name, status dict)."""
    empty = gpd.GeoDataFrame({"ref_id": [], "highway": [], "name": []}, geometry=[], crs=4326)
    status = {"source": mode, "status": "skipped", "n_features": 0,
              "n_source_features": 0, "error": None}
    if mode == "none":
        return empty, status
    try:
        if mode == "file":
            if not ref_file:
                raise ValueError("--reference file needs --reference-file")
            g = gpd.read_file(ref_file)
            g = g.set_crs(4326) if g.crs is None else g.to_crs(4326)
            g = g[g.geom_type.isin(["LineString", "MultiLineString"])].copy()
            n_source_features = int(len(g))
            g = g[g.intersects(aoi4326)].copy()
            id_col = "osm_way_id" if "osm_way_id" in g else "id" if "id" in g else None
            g["ref_id"] = (g[id_col].fillna(g.index.to_series()).astype(str)
                           if id_col else g.index.astype(str))
            for col in ("highway", "name"):
                if col not in g:
                    g[col] = None
        else:  # osm
            import osmnx as ox
            ox.settings.use_cache = True
            ox.settings.cache_folder = str(cache_dir)
            ox.settings.requests_timeout = cfg.osm_timeout_s
            ox.settings.log_console = False
            w, s, e, n = aoi4326.bounds
            highway_filter = list(cfg.osm_highway_tags) if cfg.osm_highway_tags is not None else True
            try:
                g = ox.features_from_bbox(bbox=(w, s, e, n), tags={"highway": highway_filter})
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ == "InsufficientResponseError":
                    g = empty.copy()
                else:
                    raise
            g = g[g.geom_type.isin(["LineString", "MultiLineString"])].copy() if len(g) else g
            n_source_features = int(len(g))
            if len(g):
                g["ref_id"] = [f"{a}/{b}" for a, b in g.index]
                for col in ("highway", "name"):
                    if col not in g:
                        g[col] = None
            else:
                g = empty.copy()
        keep = [c for c in ("ref_id", "osm_way_id", "highway", "ref", "route", "name",
                            "service", "tracktype", "surface", "bridge", "tunnel",
                            "sac_scale", "trail_visibility") if c in g]
        g = g[keep + ["geometry"]].reset_index(drop=True)
        status.update(status="ok", n_features=int(len(g)),
                      n_source_features=n_source_features)
        return g, status
    except Exception as exc:  # noqa: BLE001 - network / parse failures must not crash the run
        msg = f"{type(exc).__name__}: {exc}"
        status.update(status="unavailable", error=msg if len(msg) <= 160 else msg[:157] + "...")
        log.warning("Reference data unavailable (%s). Continuing without map evidence.", status["error"])
        return empty, status


# =============================================================================
# Stage 3 - geospatial matching
# =============================================================================
def match_to_reference(s: Samples, lines, ids, tags, cfg: Config):
    n = len(s.xy)
    total = float(s.along[-1]) if n else 0.0
    step = cfg.sample_step_m
    if not lines:
        return None, [{"status": "unmatched", "i0": 0, "i1": n - 1, "start_m": 0.0,
                       "end_m": total, "length_m": total, "trail": None}], np.zeros(n, bool)
    tree = STRtree(lines)
    pts = shapely.points(s.xy)
    idx, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    nearest = np.full(n, -1)
    d = np.full(n, np.inf)
    nearest[idx[0]] = idx[1]
    d[idx[0]] = dist

    ref_b = np.full(n, np.nan)
    for i in range(n):
        line = lines[nearest[i]]
        pos = line.project(pts[i])
        a = line.interpolate(max(pos - 1.5, 0))
        b = line.interpolate(min(pos + 1.5, line.length))
        if (a.x, a.y) != (b.x, b.y):
            ref_b[i] = math.degrees(math.atan2(b.x - a.x, b.y - a.y)) % 360
    diff = bearing_diff(s.bearing, ref_b)
    diff = np.where(np.isnan(diff), 90.0, diff)

    near_tight = d <= cfg.tol_tight_m
    near_loose = d <= cfg.tol_loose_m
    supported = near_tight & (diff <= cfg.max_bearing_diff_deg)

    closed = close_gaps(supported, max(1, int(cfg.min_run_m / step)))
    sections, ok = build_sections(s, closed, step, cfg.min_run_m)
    for sec in sections:
        if sec["status"] == "matched":
            sel = nearest[sec["i0"]:sec["i1"] + 1][supported[sec["i0"]:sec["i1"] + 1]]
            sec["trail"] = ids[int(np.bincount(sel).argmax())] if len(sel) else None
        else:
            sec["trail"] = None

    runs = [r for r in sections if r["status"] == "matched"]
    longest = max((r["length_m"] for r in runs), default=0.0)
    sel = nearest[supported]
    best = int(np.bincount(sel).argmax()) if len(sel) else None
    metrics = {
        "n_samples": int(n), "length_m": total,
        "cov_tight": float(near_tight.mean()),
        "cov_tight_dir": float(supported.mean()),
        "cov_loose": float(near_loose.mean()),
        "median_dist_m": float(np.median(d)), "p90_dist_m": float(np.percentile(d, 90)),
        "max_dist_m": float(d.max()), "min_dist_m": float(d.min()),
        "longest_run_m": float(longest), "longest_run_frac": float(longest / total) if total else 0.0,
        "n_matched_sections": len(runs), "n_unmatched_sections": len(sections) - len(runs),
        "best_trail": ids[best] if best is not None else None,
        "best_trail_tags": tags[best] if best is not None else None,
        "best_trail_share": float((sel == best).mean()) if best is not None and len(sel) else 0.0,
        "n_reference_trails": len(lines),
    }
    return metrics, sections, ok


def build_sections(s: Samples, closed: np.ndarray, step: float, min_run_m: float):
    n = len(closed)
    ok = closed.copy()
    for i0, i1 in bool_runs(closed):
        if s.along[i1] - s.along[i0] + step < min_run_m:
            ok[i0:i1 + 1] = False
    sections, i = [], 0
    while i < n:
        j = i
        while j + 1 < n and ok[j + 1] == ok[i]:
            j += 1
        length = float(s.along[j] - s.along[i] + step)
        sections.append({"status": "matched" if ok[i] else "unmatched", "i0": i, "i1": j,
                         "start_m": float(s.along[i]), "end_m": float(s.along[j]),
                         "length_m": min(length, float(s.along[-1]))})
        i = j + 1
    return sections, ok


def yellow_relation(s: Samples, yellow_m, cfg: Config):
    """Informational only - never used in the decision."""
    if yellow_m is None:
        return None
    d = shapely.distance(shapely.points(s.xy), yellow_m)
    return {"min_dist_m": float(d.min()), "median_dist_m": float(np.median(d)),
            "frac_within_tight_tol": float((d <= cfg.tol_tight_m).mean()),
            "note": "informational only; the red route is not required to follow the yellow route"}


# =============================================================================
# Stage 4 - terrain verification
# =============================================================================
@dataclass
class Georef:
    a: float            # pixels per EPSG:3857 unit
    tx: float
    ty: float
    method: str
    residual_px: float
    frac_route_in_image: float
    frac_within_6px: float
    mask_coverage: float
    ground_m_per_px: float
    ok: bool
    notes: list

    def to_px(self, xy3857: np.ndarray) -> np.ndarray:
        return np.column_stack([self.a * xy3857[:, 0] + self.tx, -self.a * xy3857[:, 1] + self.ty])


def detect_overlay_masks(vis_bgr: np.ndarray):
    hsv = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = (((h <= 8) | (h >= 172)) & (s >= 150) & (v >= 150)).astype(np.uint8)
    yel = ((h >= 20) & (h <= 35) & (s >= 150) & (v >= 170)).astype(np.uint8)

    def keep_big(m, min_px=30):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]
        return np.isin(lab, keep).astype(np.uint8)

    return keep_big(red), keep_big(yel)


def _chamfer_cost(a, tx, ty, red_xy, dt_red, mask_pts, yel_xy, dt_yel, shape, trunc=15.0):
    h, w = shape
    px, py = a * red_xy[:, 0] + tx, -a * red_xy[:, 1] + ty
    ins = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    if ins.sum() < max(10, 0.5 * len(px)):
        return 1e6
    fwd = np.minimum(map_coordinates(dt_red, [py[ins], px[ins]], order=1), trunc).mean()
    bwd = np.minimum(cKDTree(np.column_stack([px[ins], py[ins]])).query(mask_pts)[0], trunc).mean()
    cost = fwd + bwd
    if yel_xy is not None:
        qx, qy = a * yel_xy[:, 0] + tx, -a * yel_xy[:, 1] + ty
        qi = (qx >= 0) & (qx <= w - 1) & (qy >= 0) & (qy <= h - 1)
        if qi.sum() >= 10:
            cost += np.minimum(map_coordinates(dt_yel, [qy[qi], qx[qi]], order=1), trunc).mean()
    return cost


def fit_georef(vis_bgr, red_xy, yel_xy, image_bounds, to3857_from4326, lat0, cfg: Config):
    """Fit north-up Web-Mercator georeferencing (pixel = a*X + tx, a*Y flipped) to the visible screenshot.

    Uses detected red/yellow overlay pixels only to *locate and verify* the geometry; the decision
    never rests on pixel colour.
    """
    h, w = vis_bgr.shape[:2]
    notes = []
    red_mask, yel_mask = detect_overlay_masks(vis_bgr)
    if red_mask.sum() < 30:
        return None, {"error": "no red overlay pixels detected in Map_01 - cannot verify alignment"}
    dt_red = cv2.distanceTransform((1 - red_mask).astype(np.uint8), cv2.DIST_L2, 3)
    use_yel = yel_xy is not None and yel_mask.sum() >= 200
    dt_yel = cv2.distanceTransform((1 - yel_mask).astype(np.uint8), cv2.DIST_L2, 3) if use_yel else None
    ys, xs = np.nonzero(red_mask)
    mask_pts = np.column_stack([xs, ys]).astype(float)
    if len(mask_pts) > 800:
        mask_pts = mask_pts[np.random.default_rng(0).choice(len(mask_pts), 800, replace=False)]

    if image_bounds:
        wlon, slat, elon, nlat = image_bounds
        xw, ys_ = to3857_from4326.transform(wlon, slat)
        xe, yn = to3857_from4326.transform(elon, nlat)
        a = w / (xe - xw)
        if abs((h / (yn - ys_)) / a - 1) > 0.02:
            notes.append("image-bounds aspect ratio differs from the screenshot's by >2%.")
        tx, ty = -a * xw, a * yn
        method = "image_bounds"
        scale_rng, shift_rng = 0.01, 8
    else:
        xs_, ys3 = xs, ys
        pw, ph = xs_.max() - xs_.min(), ys3.max() - ys3.min()
        gw, gh = np.ptp(red_xy[:, 0]), np.ptp(red_xy[:, 1])
        est = [pw / gw] if gw > 1 and pw > 10 else []
        est += [ph / gh] if gh > 1 and ph > 10 else []
        if not est:
            return None, {"error": "red overlay too small/degenerate for automatic scale estimation"}
        a = float(np.median(est))
        if len(est) == 2 and abs(est[0] / est[1] - 1) > 0.15:
            notes.append("horizontal/vertical scale estimates disagree by >15% (map tilted/rotated?).")
        cx, cy = (xs_.min() + xs_.max()) / 2, (ys3.min() + ys3.max()) / 2
        gx, gy = (red_xy[:, 0].min() + red_xy[:, 0].max()) / 2, (red_xy[:, 1].min() + red_xy[:, 1].max()) / 2
        tx, ty = cx - a * gx, cy + a * gy
        method = "auto_fit_to_overlay"
        scale_rng, shift_rng = 0.06, 16

    def cost(a_, tx_, ty_):
        return _chamfer_cost(a_, tx_, ty_, red_xy, dt_red, mask_pts, yel_xy if use_yel else None,
                             dt_yel, (h, w))

    best = (cost(a, tx, ty), a, tx, ty)
    for ds_n, ds_step, sh_rng, sh_step in ((scale_rng, scale_rng / 6, shift_rng, 2.0),
                                           (scale_rng / 7.5, scale_rng / 30, 2.0, 0.5)):
        _, a0, tx0, ty0 = best
        for ds in np.arange(-ds_n, ds_n + 1e-9, ds_step):
            for dx in np.arange(-sh_rng, sh_rng + 1e-9, sh_step):
                for dy in np.arange(-sh_rng, sh_rng + 1e-9, sh_step):
                    c = cost(a0 * (1 + ds), tx0 + dx, ty0 + dy)
                    if c < best[0]:
                        best = (c, a0 * (1 + ds), tx0 + dx, ty0 + dy)
    _, a, tx, ty = best

    px, py = a * red_xy[:, 0] + tx, -a * red_xy[:, 1] + ty
    ins = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    frac_in = float(ins.mean())
    if ins.sum() >= 5:
        d_fwd = map_coordinates(dt_red, [py[ins], px[ins]], order=1)
        residual, frac6 = float(np.minimum(d_fwd, 15).mean()), float((d_fwd <= 6).mean())
        mask_cov = float((cKDTree(np.column_stack([px[ins], py[ins]])).query(mask_pts)[0] <= 6).mean())
    else:
        residual, frac6, mask_cov = 99.0, 0.0, 0.0
    mpp = (1.0 / a) * math.cos(math.radians(lat0))
    ok = (residual <= cfg.max_align_residual_px and frac6 >= 0.85 and mask_cov >= 0.85 and frac_in >= 0.8)
    if not ok:
        notes.append(f"alignment check failed (residual {residual:.1f}px, on-overlay {frac6:.0%}, "
                     f"overlay-covered {mask_cov:.0%}, in-image {frac_in:.0%}).")
    return Georef(a, tx, ty, method, residual, frac_in, frac6, mask_cov, mpp, bool(ok), notes), {}


def ridge_response(gray: np.ndarray, sigmas) -> np.ndarray:
    """Sign-agnostic multi-scale line (ridge) strength; blobs suppressed by the eigenvalue ratio."""
    g = gray.astype(np.float32) / 255.0
    out = np.zeros_like(g)
    for s in sigmas:
        b = cv2.GaussianBlur(g, (0, 0), s)
        dxx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
        tmp = np.sqrt(((dxx - dyy) / 2) ** 2 + dxy ** 2)
        l1, l2 = (dxx + dyy) / 2 + tmp, (dxx + dyy) / 2 - tmp
        big_first = np.abs(l1) >= np.abs(l2)
        big, small = np.where(big_first, l1, l2), np.where(big_first, l2, l1)
        ratio = np.abs(small) / (np.abs(big) + 1e-9)
        out = np.maximum(out, np.abs(big) * np.exp(-(ratio ** 2) / (2 * 0.5 ** 2)) * s ** 2)
    return out


def tangents_px(pts: np.ndarray, part: np.ndarray) -> np.ndarray:
    t = np.tile([1.0, 0.0], (len(pts), 1))
    k = 2
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    for p in np.unique(part):
        m = part == p
        q = pts[m]
        if len(q) < 2:
            continue
        qs = np.column_stack([np.convolve(np.pad(q[:, j], (k, k), mode="edge"), ker, mode="valid")
                              for j in range(2)])
        g = np.gradient(qs, axis=0)
        nrm = np.linalg.norm(g, axis=1, keepdims=True)
        nrm[nrm == 0] = 1
        t[m] = g / nrm
    return t


def lateral_max(resp, pts, nrm, shift_px, lat_px):
    """Max ridge strength within +/-lat_px of (route shifted by shift_px along its normal)."""
    vals = []
    for o in np.arange(-lat_px, lat_px + 0.01, 1.0):
        p = pts + nrm * (shift_px + o)
        vals.append(map_coordinates(resp, [p[:, 1], p[:, 0]], order=1, mode="constant", cval=np.nan))
    return np.fmax.reduce(vals)


def analyse_terrain(hid_bgr, pts_px, part, georef: Georef, cfg: Config, step_m: float):
    """Is there a linear feature beneath the route that the shifted control lines do not have?"""
    mpp = georef.ground_m_per_px
    out = {"status": "ok", "usable_for_accept": False, "usable_for_reject": False, "score": float("nan"),
           "run_frac": 0.0, "frac_exceed": float("nan"), "ground_m_per_px": mpp, "notes": [],
           "canopy_dense": None, "green_fraction": None, "median_gray": None}
    art = {}
    if not georef.ok:
        out.update(status="not_assessable", notes=["georeferencing could not be verified against the overlay"])
        return out, art
    if mpp > cfg.max_ground_m_per_px:
        out.update(status="not_assessable",
                   notes=[f"ground resolution {mpp:.2f} m/px is too coarse to see a footpath "
                          f"(limit {cfg.max_ground_m_per_px} m/px)"])
        return out, art

    gray = cv2.cvtColor(hid_bgr, cv2.COLOR_BGR2GRAY)
    sigmas = sorted({round(min(5.0, max(1.0, w_ / mpp)), 1) for w_ in (1.0, 2.0, 3.0)})
    resp = ridge_response(gray, sigmas)
    nrm_t = tangents_px(pts_px, part)
    nrm = np.column_stack([-nrm_t[:, 1], nrm_t[:, 0]])
    lat_px = max(1, int(math.ceil(cfg.lateral_tol_m / mpp)))

    r_route = lateral_max(resp, pts_px, nrm, 0.0, lat_px)
    ctrl_cols, ctrl_shifts = [], []
    for off_m in cfg.control_offsets_m:
        for sgn in (-1, 1):
            shift = sgn * off_m / mpp
            ctrl_cols.append(lateral_max(resp, pts_px, nrm, shift, lat_px))
            ctrl_shifts.append(shift)
    ctrl = np.column_stack(ctrl_cols)
    nv = (~np.isnan(ctrl)).sum(axis=1)
    valid = (~np.isnan(r_route)) & (nv >= max(3, len(ctrl_cols) - 2))
    out["frac_valid_samples"] = float(valid.mean())
    if valid.mean() < 0.8:
        out.update(status="not_assessable", notes=["route runs outside the screenshot or too close to its edge"])
        return out, art

    beats = np.nansum(r_route[:, None] > ctrl, axis=1)
    exceed = valid & (beats >= nv - 1)          # beats all but at most one control line
    null_p = 2.0 / (len(ctrl_cols) + 1)         # chance of that happening with no path
    frac = float(exceed[valid].mean())
    out["frac_exceed"] = frac
    out["null_expectation"] = null_p
    out["score"] = float(np.clip((frac - null_p) / (1 - null_p), 0, 1))
    closed = close_gaps(exceed, max(1, int(cfg.terrain_gap_close_m / step_m)))
    runs = bool_runs(closed)
    out["run_frac"] = float(max((i1 - i0 + 1 for i0, i1 in runs), default=0) / valid.sum())

    # canopy / visibility proxy (HEURISTIC - calibrate on real HERE imagery)
    corridor = np.zeros(gray.shape, np.uint8)
    for p in np.unique(part):
        q = np.round(pts_px[part == p]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(corridor, [q], False, 255, int(max(3, 2 * 15)))
    sel = corridor > 0
    f = hid_bgr.astype(np.float32) / 255.0
    exg = 2 * f[..., 1] - f[..., 2] - f[..., 0]
    out["green_fraction"] = float((exg[sel] > 0.05).mean())
    out["median_gray"] = float(np.median(gray[sel]))
    out["canopy_dense"] = bool(out["green_fraction"] >= cfg.canopy_green_fraction
                               and out["median_gray"] <= cfg.canopy_dark_gray)
    out["usable_for_accept"] = True
    out["usable_for_reject"] = not out["canopy_dense"]
    if out["canopy_dense"]:
        out["notes"].append("corridor looks like dense, dark, green canopy - a trail may be hidden, so "
                            "'no visible path' is not evidence against the route")
    out["note_scope"] = ("positive terrain evidence = a linear feature under the route; it cannot tell a walking "
                         "path from a stream, road edge or fence line")
    art = {"resp": resp, "ctrl_shifts": ctrl_shifts, "nrm": nrm, "exceed": exceed, "valid": valid}
    return out, art


# =============================================================================
# Stage 5 - decision engine
# =============================================================================
def decide(cfg: Config, route: dict, ref: dict, match: dict | None, sections: list, terrain: dict):
    reasons: list[str] = []
    t_usable = terrain["usable_for_accept"]
    t_strong = bool(t_usable and terrain["score"] >= cfg.terrain_strong_score
                    and terrain["run_frac"] >= cfg.terrain_strong_run)
    t_weak = bool(terrain["usable_for_reject"] and terrain["score"] <= cfg.terrain_weak_score)
    ref_ok = ref["status"] == "ok" and ref["n_features"] > 0
    map_strong = bool(match and match["cov_tight_dir"] >= cfg.map_strong_coverage
                      and match["longest_run_frac"] >= cfg.map_strong_longest_run)
    map_far = bool(match and match["min_dist_m"] >= cfg.far_from_map_m)
    basis = {"map_strong": map_strong, "terrain_strong": t_strong, "terrain_weak_and_usable": t_weak,
             "terrain_would_accept": t_strong}

    def result(decision, confidence, why):
        return {"decision": decision, "confidence": confidence, "reasons": why, "basis": basis}

    if route["length_m"] < cfg.min_route_length_m:
        return result(DECISION_MANUAL, "n/a", [f"Red route is only {route['length_m']:.0f} m long - too short to assess."])

    if map_strong:
        why = [f"{match['cov_tight_dir']:.0%} of the route lies within {cfg.tol_tight_m:.0f} m of, and runs "
               f"parallel to, mapped line {match['best_trail']} (longest continuous match "
               f"{match['longest_run_frac']:.0%} of the route)."]
        if t_weak:
            why.append("BUT terrain imagery shows no linear feature beneath the route although the canopy "
                       "does not obscure it - the map and the imagery conflict.")
            return result(DECISION_MANUAL, "n/a", why)
        if t_strong:
            why.append(f"Terrain imagery independently shows a linear feature along the route "
                       f"(score {terrain['score']:.2f}).")
            return result(DECISION_ACCEPT, "high", why)
        if t_usable:
            why.append(f"Terrain imagery was not conclusive (score {terrain['score']:.2f}), so this rests on "
                       f"map data alone.")
        else:
            why.append("Terrain imagery could not be used (" + ("; ".join(terrain.get("notes", [])) or terrain["status"])
                       + "), so this rests on map data alone.")
        return result(DECISION_ACCEPT, "medium", why)

    if t_strong and cfg.allow_terrain_only_accept:
        why = [f"No sufficient mapped-line match, but imagery shows a continuous linear feature under the "
               f"route (score {terrain['score']:.2f}, continuity {terrain['run_frac']:.0%}).",
               "Terrain-only acceptance cannot distinguish a walking path from a stream or road edge."]
        return result(DECISION_ACCEPT, "low", why)

    if ref_ok and map_far and t_weak:
        why = [f"Route never comes within {cfg.far_from_map_m:.0f} m of any of the "
               f"{match['n_reference_trails']} mapped reference line geometr{'y' if match['n_reference_trails'] == 1 else 'ies'} "
               f"in the area (map data was retrieved successfully).",
               f"Imagery is usable, the canopy is not dense, and no linear feature stands out beneath the "
               f"route (score {terrain['score']:.2f}).",
               "Absence of a mapped line alone would not justify this - it is the clear imagery that does."]
        return result(DECISION_REJECT, "medium", why)

    # ---- Manual review: say why ------------------------------------------------------------
    if ref["status"] == "unavailable":
        reasons.append(f"Reference map data could not be retrieved ({ref['error']}); no map evidence either way.")
    elif ref["status"] == "skipped":
        reasons.append("No reference map data was requested.")
    elif not ref_ok:
        reasons.append("No mapped reference lines were found around the route - this says nothing about whether a path exists.")
    elif match:
        un = [x for x in sections if x["status"] == "unmatched"]
        if match["cov_tight_dir"] > 0:
            reasons.append(f"Partial map match: {match['cov_tight_dir']:.0%} of the route follows a mapped reference line; "
                           f"{len(un)} unmatched section(s): "
                           + ", ".join(f"{x['start_m']:.0f}-{x['end_m']:.0f} m" for x in un[:6]) + ".")
        elif not map_far:
            reasons.append(f"Mapped reference lines exist within {match['min_dist_m']:.0f} m but none matches the route's "
                           f"position and direction (possible alternative path).")
        else:
            reasons.append("No mapped reference line near the route.")
    if not t_usable:
        why_t = "; ".join(terrain.get("notes", [])) or terrain["status"]
        reasons.append(f"Terrain stage could not assess the route: {why_t}.")
    else:
        if terrain.get("canopy_dense") and not t_strong:
            reasons.append("Dense canopy: imagery cannot rule a trail out, so a missing visible path counts for nothing.")
        if t_strong:
            reasons.append(f"Imagery shows a linear feature under the route (score {terrain['score']:.2f}, "
                           f"continuity {terrain['run_frac']:.0%}) but terrain-only acceptance is disabled "
                           f"(enable with --allow-terrain-accept to measure it).")
        elif terrain["score"] > cfg.terrain_weak_score:
            reasons.append(f"Imagery evidence is partial (score {terrain['score']:.2f}, "
                           f"continuity {terrain['run_frac']:.0%}).")
        elif t_weak and not ref_ok:
            reasons.append("Imagery shows no clear path, but without map data this is not enough to reject.")
    return result(DECISION_MANUAL, "n/a", reasons or ["Evidence insufficient or conflicting."])


# =============================================================================
# Outputs
# =============================================================================
def plot_overview(path, red_m, yellow_m, ref_lines, sections, s, decision, aoi_m):
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=110)
    for i, ln in enumerate(ref_lines):
        ax.plot(*ln.xy, color="#6c757d", lw=1.3, ls="--", zorder=1, label="mapped reference line" if i == 0 else None)
    if yellow_m is not None and yellow_m.intersects(aoi_m):
        for g in (yellow_m.geoms if yellow_m.geom_type == "MultiLineString" else [yellow_m]):
            ax.plot(*g.xy, color="#f2b705", lw=3, zorder=2, label="yellow main route")
    done = set()
    for sec in sections:
        i0, i1 = sec["i0"], min(sec["i1"] + 2, len(s.xy))
        if i1 - i0 < 2:
            continue
        col, lab = ("#2a9d8f", "red route - matched to reference line") if sec["status"] == "matched" else \
                   ("#d62828", "red route - no mapped match")
        ax.plot(s.xy[i0:i1, 0], s.xy[i0:i1, 1], color=col, lw=3.5, zorder=3, label=None if lab in done else lab)
        done.add(lab)
    x0, y0, x1, y1 = aoi_m.bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("metres (local UTM)")
    ax.set_ylabel("metres (local UTM)")
    ax.set_title(f"Red route vs mapped reference lines  -  recommendation: {decision['decision']}"
                 + (f" ({decision['confidence']})" if decision["confidence"] != "n/a" else ""))
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_terrain(path, vis_bgr, hid_bgr, pts_px, georef, yel_px, art, terrain):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2), dpi=85)
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)  # noqa: E731
    axes[0].imshow(rgb(vis_bgr))
    if pts_px is not None:
        axes[0].plot(pts_px[:, 0], pts_px[:, 1], ".", color="cyan", ms=1.6)
    if yel_px is not None:
        axes[0].plot(yel_px[:, 0], yel_px[:, 1], ".", color="blue", ms=1.0)
    axes[0].set_title(f"Alignment check: projected route (cyan) on visible overlay\n"
                      f"{georef.method}; residual {georef.residual_px:.1f}px; "
                      f"{'OK' if georef.ok else 'FAILED'}" if georef else "Alignment: not available")
    axes[1].imshow(rgb(hid_bgr))
    if pts_px is not None and art:
        for sh in art["ctrl_shifts"]:
            c = pts_px + art["nrm"] * sh
            axes[1].plot(c[:, 0], c[:, 1], "-", color="white", lw=0.4, alpha=0.35)
        ex = art["exceed"]
        axes[1].scatter(pts_px[~ex, 0], pts_px[~ex, 1], s=3, c="orange")
        axes[1].scatter(pts_px[ex, 0], pts_px[ex, 1], s=5, c="cyan")
    elif pts_px is not None:
        axes[1].plot(pts_px[:, 0], pts_px[:, 1], ".", color="cyan", ms=1.6)
    sc = terrain.get("score")
    axes[1].set_title("Clean terrain: route samples (cyan = line feature beats controls, orange = not)\n"
                      f"white = control lines; terrain score {sc:.2f}" if sc == sc else
                      "Clean terrain (terrain stage not assessable)")
    if art:
        axes[2].imshow(art["resp"], cmap="magma", vmax=np.percentile(art["resp"], 99.5))
        axes[2].plot(pts_px[:, 0], pts_px[:, 1], "-", color="cyan", lw=0.6, alpha=0.7)
    axes[2].set_title("Ridge (line-feature) response")
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


LOG_COLUMNS = ["timestamp", "ticket_id", "decision", "confidence", "route_length_m", "ref_status",
               "n_ref_trails", "map_cov_tight_dir", "map_cov_loose", "map_longest_run_frac", "map_min_dist_m",
               "terrain_status", "terrain_score", "terrain_run_frac", "canopy_dense", "align_residual_px",
               "terrain_would_accept", "reasons",
               "human_decision", "human_reason", "problem_sections", "reviewer_confidence"]


def append_review_log(path: Path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


# =============================================================================
# Orchestration
# =============================================================================
def run(args) -> dict:
    cfg = load_config(args.config)
    if args.osm_timeout is not None:
        cfg.osm_timeout_s = args.osm_timeout
    if args.allow_terrain_accept:
        cfg.allow_terrain_only_accept = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ticket = args.ticket_id or Path(args.geojson).resolve().parent.name

    # ---- Stage 1 -----------------------------------------------------------------------
    log.info("Stage 1: GeoJSON inspection")
    red4326, yel4326, insp = load_routes(Path(args.geojson))
    utm = gpd.GeoSeries([red4326], crs=4326).estimate_utm_crs()
    to_m = lambda g: gpd.GeoSeries([g], crs=4326).to_crs(utm).iloc[0]  # noqa: E731
    red_m = to_m(red4326)
    yel_m = to_m(yel4326) if yel4326 is not None else None
    route = summarise_route(red4326, red_m)
    route["crs_metric"] = str(utm)
    insp["red"] = route
    if yel_m is not None:
        insp["yellow"] = {"length_m": float(yel_m.length)}
    log.info("  red route: %.0f m, %d part(s), %d segments; metric CRS %s",
             route["length_m"], route["n_parts"], route["n_segments"], utm.to_string())
    s = sample_route(red_m, cfg.sample_step_m)

    # ---- Stage 2 -----------------------------------------------------------------------
    log.info("Stage 2: reference map data (%s)", args.reference)
    search_buffer_m = float(cfg.aoi_buffer_m if cfg.aoi_buffer_m is not None else red_m.length)
    aoi_m = red_m.buffer(search_buffer_m).envelope
    aoi4326 = gpd.GeoSeries([aoi_m], crs=utm).to_crs(4326).iloc[0]
    ref_gdf, ref_status = get_reference(args.reference, aoi4326, cfg, out / "cache", args.reference_file)
    ref_status["search_buffer_m"] = search_buffer_m
    ref_m = ref_gdf.to_crs(utm) if len(ref_gdf) else ref_gdf
    lines, ids, tags = [], [], []
    for _, r in ref_m.iterrows():
        for g in (r.geometry.geoms if r.geometry.geom_type == "MultiLineString" else [r.geometry]):
            lines.append(g)
            ids.append(r["ref_id"])
            tags.append({k: r[k] for k in ref_m.columns if k not in ("geometry", "ref_id") and r[k] == r[k] and r[k] is not None})
    log.info("  status=%s, %d mapped reference line geometries in the search area",
             ref_status["status"], len(lines))
    if args.reference == "file" and ref_status["status"] == "ok":
        log.info("  reference file: %d line features total; %d intersect the %.0f m search area",
                 ref_status["n_source_features"], ref_status["n_features"], search_buffer_m)

    # ---- Stage 2b ----------------------------------------------------------------------
    satellite = {"status": "skipped", "reason": "disabled by --no-satellite"}
    if not args.no_satellite:
        log.info("Stage 2b: Sentinel-2 satellite imagery")
        try:
            satellite = retrieve_satellite_imagery(
                red4326,
                out,
                reference_gdf=ref_gdf,
                start_date=args.satellite_start_date,
                end_date=args.satellite_end_date,
                max_cloud=args.satellite_max_cloud,
                margin_m=args.satellite_margin_m,
                tile_size_km=args.satellite_tile_size_km,
            )
        except SatelliteImageryError as exc:
            satellite = {"status": "unavailable", "error": str(exc)}
            log.error("  satellite imagery unavailable: %s", exc)
        else:
            log.info("  %s; %d acquisition tile(s); %d missing tile(s)",
                     satellite["status"], len(satellite["acquisitions"]),
                     len(satellite["missing_tiles_projected"]))

    # ---- Stage 3 -----------------------------------------------------------------------
    log.info("Stage 3: geospatial matching")
    match, sections, _ = match_to_reference(s, lines, ids, tags, cfg)
    if match:
        log.info("  tight+direction coverage %.0f%%, loose %.0f%%, median distance %.1f m, longest run %.0f%%",
                 100 * match["cov_tight_dir"], 100 * match["cov_loose"], match["median_dist_m"],
                 100 * match["longest_run_frac"])
    yrel = yellow_relation(s, yel_m, cfg)

    # ---- Stage 4 -----------------------------------------------------------------------
    log.info("Stage 4: terrain verification")
    terrain = {"status": "skipped", "usable_for_accept": False, "usable_for_reject": False,
               "score": float("nan"), "run_frac": 0.0, "notes": ["no imagery supplied"]}
    georef, art, pts_px, yel_px, vis, hid = None, {}, None, None, None, None
    if args.visible and args.hidden:
        vis, hid = cv2.imread(args.visible), cv2.imread(args.hidden)
        if vis is None or hid is None:
            terrain = {**terrain, "status": "not_assessable", "notes": ["could not read screenshot file(s)"]}
        elif vis.shape != hid.shape:
            terrain = {**terrain, "status": "not_assessable",
                       "notes": [f"screenshots differ in size {vis.shape[:2]} vs {hid.shape[:2]} - not the same camera view"]}
        else:
            to3857_ll = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
            to3857_m = pyproj.Transformer.from_crs(utm, 3857, always_xy=True)
            fit_s = sample_route(red_m, 1.0)
            red3857 = np.column_stack(to3857_m.transform(fit_s.xy[:, 0], fit_s.xy[:, 1]))
            yel3857 = None
            if yel_m is not None:
                ys_ = sample_route(yel_m, 2.0)
                yel3857 = np.column_stack(to3857_m.transform(ys_.xy[:, 0], ys_.xy[:, 1]))
            lat0 = (route["bounds_lonlat"][1] + route["bounds_lonlat"][3]) / 2
            georef, err = fit_georef(vis, red3857, yel3857, args.image_bounds, to3857_ll, lat0, cfg)
            if georef is None:
                terrain = {**terrain, "status": "not_assessable", "notes": [err["error"]]}
            else:
                log.info("  georef: %s, residual %.2f px, ground %.2f m/px, alignment %s",
                         georef.method, georef.residual_px, georef.ground_m_per_px, "OK" if georef.ok else "FAILED")
                s3857 = np.column_stack(to3857_m.transform(s.xy[:, 0], s.xy[:, 1]))
                pts_px = georef.to_px(s3857)
                if yel3857 is not None:
                    yel_px = georef.to_px(yel3857)
                terrain, art = analyse_terrain(hid, pts_px, s.part, georef, cfg, cfg.sample_step_m)
                terrain["georef"] = {k: v for k, v in asdict(georef).items()}
                log.info("  terrain: status=%s score=%s continuity=%.0f%% canopy_dense=%s", terrain["status"],
                         "n/a" if terrain["score"] != terrain["score"] else f"{terrain['score']:.2f}",
                         100 * terrain["run_frac"], terrain.get("canopy_dense"))

    # ---- Stage 5 -----------------------------------------------------------------------
    log.info("Stage 5: decision engine")
    decision = decide(cfg, route, ref_status, match, sections, terrain)

    # ---- outputs -----------------------------------------------------------------------
    to4326 = pyproj.Transformer.from_crs(utm, 4326, always_xy=True)
    feats = []
    for k, sec in enumerate(sections):
        i0, i1 = sec["i0"], min(sec["i1"] + 2, len(s.xy))
        if i1 - i0 < 2:
            continue
        lon, lat = to4326.transform(s.xy[i0:i1, 0], s.xy[i0:i1, 1])
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": list(zip(lon, lat))},
                      "properties": {"section": k, "status": sec["status"], "start_m": round(sec["start_m"], 1),
                                     "end_m": round(sec["end_m"], 1), "length_m": round(sec["length_m"], 1),
                                     "matched_trail": sec.get("trail")}})
    (out / "red_sections.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    if len(ref_gdf):
        ref_gdf.to_file(out / "reference_trails_used.geojson", driver="GeoJSON")
    plot_overview(out / "overview.png", red_m, yel_m, lines, sections, s, decision, aoi_m)
    if vis is not None and hid is not None and vis.shape == hid.shape:
        plot_terrain(out / "terrain_check.png", vis, hid, pts_px, georef, yel_px, art, terrain)

    result = {
        "ticket_id": ticket, "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "recommendation": decision["decision"], "confidence": decision["confidence"],
        "reasons": decision["reasons"], "evidence_basis": decision["basis"],
        "stage1_inspection": insp, "stage2_reference": ref_status,
        "stage2_satellite_imagery": satellite,
        "stage3_matching": {"metrics": match, "yellow_relation_informational": yrel,
                            "sections": [{k: v for k, v in x.items() if k not in ("i0", "i1")} for x in sections]},
        "stage4_terrain": terrain,
        "config": asdict(cfg),
        "inputs": {k: (str(v), sha256(Path(v))) for k, v in (("geojson", args.geojson), ("visible", args.visible),
                                                              ("hidden", args.hidden)) if v and Path(v).exists()},
        "note": "Recommendation only - not a business approval. Thresholds are uncalibrated placeholders.",
    }
    (out / "result.json").write_text(json.dumps(clean_nan(result), indent=2, default=_json_default))

    un = [x for x in sections if x["status"] == "unmatched"]
    append_review_log(Path(args.review_log) if args.review_log else out.parent / "review_log.csv", {
        "timestamp": result["timestamp"], "ticket_id": ticket, "decision": decision["decision"],
        "confidence": decision["confidence"], "route_length_m": round(route["length_m"], 1),
        "ref_status": ref_status["status"], "n_ref_trails": len(lines),
        "map_cov_tight_dir": round(match["cov_tight_dir"], 3) if match else "",
        "map_cov_loose": round(match["cov_loose"], 3) if match else "",
        "map_longest_run_frac": round(match["longest_run_frac"], 3) if match else "",
        "map_min_dist_m": round(match["min_dist_m"], 1) if match else "",
        "terrain_status": terrain["status"],
        "terrain_score": "" if terrain["score"] != terrain["score"] else round(terrain["score"], 3),
        "terrain_run_frac": round(terrain["run_frac"], 3), "canopy_dense": terrain.get("canopy_dense", ""),
        "align_residual_px": round(georef.residual_px, 2) if georef else "",
        "terrain_would_accept": decision["basis"]["terrain_would_accept"],
        "reasons": " | ".join(decision["reasons"]),
        "problem_sections": "; ".join(f"{x['start_m']:.0f}-{x['end_m']:.0f}m" for x in un),
    })
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    route_input = ap.add_mutually_exclusive_group()
    route_input.add_argument("--geojson", help="input route GeoJSON (e.g. Map_Routes.geojson)")
    route_input.add_argument("--coordinates",
                             help="route coordinates as semicolon-separated longitude,latitude pairs")
    ap.add_argument("--visible", help="Map_01_Routes_Visible.png")
    ap.add_argument("--hidden", help="Map_02_Routes_Hidden.png")
    ap.add_argument("--out", default="poc_output", help="output directory for this ticket")
    ap.add_argument("--ticket-id")
    ap.add_argument("--reference", choices=["osm", "file", "none"], default="osm",
                    help="source of mapped lines (default: OpenStreetMap via OSMnx)")
    ap.add_argument("--reference-file", help="GeoJSON of mapped lines (for --reference file, e.g. an OSM/HERE export)")
    ap.add_argument("--osm-timeout", type=int, default=None,
                    help="OpenStreetMap request timeout in seconds (default: 180)")
    ap.add_argument("--no-satellite", action="store_true",
                    help="skip automatic Sentinel-2 imagery retrieval")
    ap.add_argument("--satellite-start-date", help="earliest Sentinel-2 acquisition date (YYYY-MM-DD; default: 2 years ago)")
    ap.add_argument("--satellite-end-date", help="latest Sentinel-2 acquisition date (YYYY-MM-DD; default: today)")
    ap.add_argument("--satellite-max-cloud", type=float, default=20.0,
                    help="maximum scene cloud coverage percentage (default: 20)")
    ap.add_argument("--satellite-margin-m", type=float, default=1000.0,
                    help="surrounding area to include around the route in metres (default: 1000)")
    ap.add_argument("--satellite-tile-size-km", type=float, default=20.0,
                    help="maximum side length of each STAC search tile in km (default: 20)")
    ap.add_argument("--image-bounds", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                    help="lon/lat extent of the screenshot if the app exposes it; otherwise it is fitted "
                         "automatically from the overlay pixels")
    ap.add_argument("--config", help="JSON file overriding Config thresholds")
    ap.add_argument("--allow-terrain-accept", action="store_true",
                    help="allow Accept (low confidence) on terrain evidence alone")
    ap.add_argument("--review-log", help="CSV to append to (default: ../review_log.csv next to --out)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.osm_timeout is not None and args.osm_timeout <= 0:
        ap.error("--osm-timeout must be a positive number of seconds.")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")

    if args.coordinates is None and args.geojson is None:
        try:
            args.coordinates = input(
                "Enter route coordinates as longitude,latitude pairs separated by semicolons: "
            )
        except EOFError:
            ap.error("Provide --geojson or --coordinates when standard input is not interactive.")

    if args.coordinates is not None:
        try:
            coordinates = parse_coordinates(args.coordinates)
        except ValueError as exc:
            ap.error(str(exc))
        args.geojson = str(Path(args.out) / "coordinates_route.geojson")
        write_coordinate_geojson(coordinates, Path(args.geojson))
        log.info("Created route GeoJSON from coordinates: %s", args.geojson)

    res = run(args)
    print("\n" + "=" * 70)
    print(f"RECOMMENDATION: {res['recommendation']}"
          + (f"  (confidence: {res['confidence']})" if res["confidence"] != "n/a" else ""))
    for r in res["reasons"]:
        print(f"  - {r}")
    print(f"Outputs in: {Path(args.out).resolve()}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
