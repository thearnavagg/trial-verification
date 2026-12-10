#!/usr/bin/env python3
"""
make_demo_data.py - synthetic tickets for exercising hm_route_poc.py without real HERE data.

Creates five cases, each with the three brief inputs plus an offline stand-in for the
reference trail dataset (so the POC can run without internet):

    Map_01_Routes_Visible.png   terrain + yellow + red overlays
    Map_02_Routes_Hidden.png    same terrain, overlays hidden
    Map_Routes.geojson          red + yellow route features
    reference_trails.geojson    "mapped trails" (stand-in for OSM / HERE)
    image_bounds.json           screenshot extent (to test --image-bounds)
    expected.txt                what a sensible recommendation would be

NOTE: this data is synthetic. It tests that the pipeline mechanics work; it says nothing about how
the heuristics will behave on real HERE terrain imagery.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pyproj
import shapely
import shapely.ops
from scipy.interpolate import splev, splprep
from shapely.geometry import LineString

CENTRE = (11.80, 46.40)  # lon, lat (Dolomites)
W, H, MPP = 1024, 768, 0.8  # image size, ground metres per pixel

to_utm = pyproj.Transformer.from_crs(4326, 32632, always_xy=True)
to_ll = pyproj.Transformer.from_crs(32632, 4326, always_xy=True)
to_merc = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
CX_UTM, CY_UTM = to_utm.transform(*CENTRE)
CX_M, CY_M = to_merc.transform(*CENTRE)
UNIT = MPP / math.cos(math.radians(CENTRE[1]))  # EPSG:3857 units per pixel


def local_to_ll(xy):
    lon, lat = to_ll.transform(CX_UTM + xy[:, 0], CY_UTM + xy[:, 1])
    return np.column_stack([lon, lat])


def local_to_px(xy):
    ll = local_to_ll(xy)
    X, Y = to_merc.transform(ll[:, 0], ll[:, 1])
    return np.column_stack([W / 2 + (np.asarray(X) - CX_M) / UNIT, H / 2 - (np.asarray(Y) - CY_M) / UNIT])


def image_bounds():
    xs = np.array([CX_M - W / 2 * UNIT, CX_M + W / 2 * UNIT])
    ys = np.array([CY_M - H / 2 * UNIT, CY_M + H / 2 * UNIT])
    to_ll_m = pyproj.Transformer.from_crs(3857, 4326, always_xy=True)
    west, south = to_ll_m.transform(xs[0], ys[0])
    east, north = to_ll_m.transform(xs[1], ys[1])
    return [west, south, east, north]


def smooth_path(ctrl, step=4.0):
    ctrl = np.asarray(ctrl, float)
    tck, _ = splprep([ctrl[:, 0], ctrl[:, 1]], s=0, k=min(3, len(ctrl) - 1))
    x, y = splev(np.linspace(0, 1, 3000), tck)
    pts = np.column_stack([x, y])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.column_stack([np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])])


def subpath(pts, f0, f1):
    line = LineString(pts)
    sub = shapely.ops.substring(line, f0 * line.length, f1 * line.length)
    return np.asarray(sub.coords)


def jitter(pts, sigma, rng):
    d = np.gradient(pts, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    noise = np.convolve(rng.normal(0, sigma, len(pts) + 8), np.ones(9) / 9 * 2.2, mode="valid")[: len(pts)]
    return pts + n * noise[:, None]


# ---- geometry shared by all cases (metres east/north of the image centre) ---------------------
YELLOW = smooth_path([(-390, 150), (-250, 170), (-100, 120), (60, 160), (200, 130), (390, 190)])
T1 = smooth_path([(-380, -200), (-250, -150), (-120, -170), (0, -90), (110, -40), (210, -60), (330, 20)])
O1 = smooth_path([(-390, -260), (-200, -240), (0, -270), (250, -250), (390, -280)])
WANDER = smooth_path([(-300, -30), (-170, 30), (-40, 10), (80, -20), (190, 20)])  # red with no real trail


# ---- terrain ---------------------------------------------------------------------------------
def noise_field(rng, scale):
    small = rng.normal(0, 1, (H // scale + 3, W // scale + 3)).astype(np.float32)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


def make_terrain(kind, rng):
    if kind == "forest":
        lum = 0.55 * noise_field(rng, 48) + 0.45 * noise_field(rng, 14) + 0.35 * noise_field(rng, 5)
        img = np.array([38, 70, 40], np.float32) + lum[..., None] * np.array([9, 15, 9], np.float32)
        img += rng.normal(0, 9, (H, W, 1)).astype(np.float32) * np.array([1, 1.2, 1], np.float32)
    else:  # open meadow / scree
        lum = 0.6 * noise_field(rng, 80) + 0.3 * noise_field(rng, 20)
        img = np.array([122, 135, 88], np.float32) + lum[..., None] * np.array([12, 12, 10], np.float32)
        img += rng.normal(0, 4, (H, W, 1)).astype(np.float32)
        scree = np.clip((noise_field(rng, 120) - 0.4) * 2, 0, 1)[..., None] * 0.5
        img = img * (1 - scree) + np.array([150, 145, 135], np.float32) * scree
    return np.clip(img, 0, 255)


def paint_track(img, pts_local, colour, width, base_alpha, rng, occlude):
    px = np.round(local_to_px(pts_local)).astype(int)
    alpha = np.zeros((H, W), np.float32)
    occ = np.convolve(rng.normal(0, 1, len(px) + 12), np.ones(13) / 13 * 3.0, mode="valid")[: len(px)]
    for i in range(len(px) - 1):
        a = base_alpha * (0.3 if (occlude and occ[i] < -0.7) else 1.0)
        cv2.line(alpha, tuple(px[i]), tuple(px[i + 1]), float(a), thickness=width)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)[..., None]
    return img * (1 - alpha) + np.array(colour, np.float32) * alpha


# ---- cases -----------------------------------------------------------------------------------
def build_case(name, kind, red_local, visible_trails, mapped, expected, out_root, seed):
    rng = np.random.default_rng(seed)
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)

    img = make_terrain(kind, rng)
    img = paint_track(img, YELLOW, (200, 185, 150), 6, 0.5, rng, occlude=False)
    for tr in visible_trails:
        img = paint_track(img, tr, (165, 140, 105), 3, 0.45, rng, occlude=True)
    terrain = np.clip(img, 0, 255).astype(np.uint8)  # RGB

    vis = terrain.copy()
    for pts, col in ((YELLOW, (255, 215, 0)), (red_local, (230, 30, 30))):
        cv2.polylines(vis, [np.round(local_to_px(pts)).astype(np.int32).reshape(-1, 1, 2)], False, col, 4, cv2.LINE_AA)
    cv2.imwrite(str(out / "Map_01_Routes_Visible.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "Map_02_Routes_Hidden.png"), cv2.cvtColor(terrain, cv2.COLOR_RGB2BGR))

    def feature(pts, props):
        return {"type": "Feature", "properties": props,
                "geometry": {"type": "LineString", "coordinates": [[round(a, 7), round(b, 7)] for a, b in local_to_ll(pts)]}}

    routes = {"type": "FeatureCollection", "features": [
        feature(YELLOW, {"name": "Main route", "role": "reference", "stroke": "#ffd700"}),
        feature(red_local, {"name": "Unidentified segment", "role": "candidate", "stroke": "#e61e1e"})]}
    (out / "Map_Routes.geojson").write_text(json.dumps(routes))

    ref_feats = [feature(YELLOW, {"id": "yellow-track", "highway": "track"}),
                 feature(O1, {"id": "other-path-1", "highway": "path"})]
    for tid, pts in mapped.items():
        shifted = pts[::3] + np.array([3.0, -2.0])  # the mapped geometry is simplified and offset by ~3.6 m
        shifted = np.vstack([shifted, pts[-1] + np.array([3.0, -2.0])])
        ref_feats.append(feature(shifted, {"id": tid, "highway": "path", "sac_scale": "mountain_hiking"}))
    (out / "reference_trails.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": ref_feats}))
    (out / "image_bounds.json").write_text(json.dumps(image_bounds()))
    (out / "expected.txt").write_text(expected + "\n")

    ref_lines = [LineString(f["geometry"]["coordinates"]) for f in ref_feats]
    red_ll = LineString(local_to_ll(red_local))
    print(f"  {name}: red {LineString(red_local).length:.0f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path("data") / "demo_cases"))
    args = ap.parse_args()
    root = Path(args.out)
    print(f"Writing demo tickets to {root}/")
    rng = np.random.default_rng(7)

    red_ab = jitter(subpath(T1, 0.15, 0.75), 1.5, rng)
    build_case("A_valid_mapped", "forest", red_ab, [T1], {"trail-T1": T1},
               "Accept - red follows a mapped trail that is also visible in the imagery", root, 1)
    build_case("B_valid_unmapped", "forest", red_ab, [T1], {},
               "Manual review by default (no mapped trail; imagery shows a path - Accept with --allow-terrain-accept)", root, 2)

    build_case("C_invalid_dense_forest", "forest", WANDER, [], {},
               "Manual review - no trail visible but dense canopy means imagery cannot rule one out", root, 3)
    build_case("D_invalid_open_ground", "open", WANDER, [], {},
               "Reject - clear open ground, no visible path, no mapped trail anywhere near", root, 4)

    stem = subpath(T1, 0.30, 0.55)
    p0 = stem[-1]
    branch = smooth_path([p0, p0 + (30, -30), p0 + (80, -70), p0 + (115, -120)])
    red_e = jitter(np.vstack([stem, branch[1:]]), 1.5, rng)
    build_case("E_partial_match", "forest", red_e, [T1], {"trail-T1": T1},
               "Manual review - first part follows a mapped trail, second part leaves it into trackless forest", root, 5)
    print("Done.")


if __name__ == "__main__":
    main()
